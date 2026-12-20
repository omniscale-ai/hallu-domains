"""Did a stage stop because the subscription window is spent? Ask the runner's own rules.

**This exists because a hand-written copy of the markers drifted, and the auto-resume
silently died.** ``scripts/run_opus_error_recovery_v2.sh`` grepped for
``SubscriptionLimitExhausted|usage limit|DailyQuotaExhausted``. The message the CLI
actually prints is::

    ⛔ STOPPED EARLY: Subscription allowance spent: You've hit your session limit ·
       resets 3:20am (Europe/Budapest)

which contains **none of those three strings** ("session limit", not "usage limit"). The
stage was a textbook window stop, was classified as a defect, and the pipeline ended after
44 of 170 graphs instead of waiting ~2 h and continuing.

So the driver no longer owns a pattern. It calls this, which imports
:data:`src.client_claude_cli._LIMIT_EXHAUSTED_MARKERS` and
:data:`~src.client_claude_cli._NOT_YOUR_LIMIT_MARKERS` (the same tuples
``classify_limit_failure`` uses), so a wording change has one place to be fixed, not two.

It also reads the reset time out of the message when one is given ("resets 3:20am") and
prints how long to wait, so the driver sleeps until the window actually clears instead of
polling blindly.

Usage::

    python scripts/is_window_stop.py <captured-stage-output>
    # exit 0  -> a spent usage window; stdout is the seconds to wait
    # exit 1  -> anything else; do not retry
"""

from __future__ import annotations

import re
import sys
from datetime import datetime, timedelta
from pathlib import Path

# Run as a plain script (`python scripts/is_window_stop.py`), so the repo root is not on
# sys.path and `import src...` would fail. A failed import that looked like "not a window
# stop" would silently disable the auto-resume this file exists to make reliable: the same
# class of failure, one layer up.
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

#: Fallback wait when the message names no reset time.
DEFAULT_WAIT_S = 900
#: Never wait longer than this in one go, so a misparsed time cannot park the run for days.
MAX_WAIT_S = 6 * 3600
#: Wake a little after the stated reset, since the clock is the server's, not ours.
RESET_GRACE_S = 120
#: Longer than any observed rolling window. A computed wait above this means the
#: message is stale, not that the window is far away.
LIKELY_WINDOW_S = 5 * 3600 + 1800

_RESET_RE = re.compile(
    r"resets?\s+(?:(?P<dow>mon|tue|wed|thu|fri|sat|sun)[a-z]*\s+)?"
    r"(?P<h>\d{1,2})(?::(?P<m>\d{2}))?\s*(?P<ampm>am|pm)?",
    re.IGNORECASE,
)


def seconds_until_reset(text: str, now: datetime | None = None) -> int | None:
    """Seconds until the reset time the message names, or ``None`` if it names none.

    The time is printed in the server's local zone with the zone in parentheses, and we
    do not attempt to convert: the message is rendered in the machine's own local time in
    every case observed, so it is read as local. A misread only costs a wait, and the
    retry re-checks rather than assuming.
    """
    match = _RESET_RE.search(text)
    if not match:
        return None
    now = now or datetime.now()
    hour = int(match.group("h"))
    minute = int(match.group("m") or 0)
    ampm = (match.group("ampm") or "").lower()
    if ampm == "pm" and hour != 12:
        hour += 12
    elif ampm == "am" and hour == 12:
        hour = 0
    if not (0 <= hour <= 23 and 0 <= minute <= 59):
        return None
    target = now.replace(hour=hour, minute=minute, second=0, microsecond=0)
    if target <= now:                      # the named time already passed today
        target += timedelta(days=1)
    wait = int((target - now).total_seconds()) + RESET_GRACE_S
    # A wait longer than a rolling window means the named time is behind us and rolled
    # to tomorrow: this message is stale and the window has almost certainly already
    # cleared. Retrying soon costs one failed call; sleeping on it costs the night. A
    # 3:20am reset read at 07:48 would otherwise park the run until 03:20 the next day.
    if wait > LIKELY_WINDOW_S:
        return DEFAULT_WAIT_S
    return max(60, min(wait, MAX_WAIT_S))


def main(argv: list[str]) -> int:
    if len(argv) != 2:
        print(f"usage: {argv[0]} <captured-stage-output>", file=sys.stderr)
        return 2
    try:
        text = Path(argv[1]).read_text(encoding="utf-8", errors="replace")
    except OSError as exc:
        print(f"cannot read {argv[1]}: {exc}", file=sys.stderr)
        return 1

    # Imported, never re-typed. This is the whole point of the module.
    try:
        from src.client_claude_cli import (
            _LIMIT_EXHAUSTED_MARKERS, _NOT_YOUR_LIMIT_MARKERS)
    except Exception as exc:  # noqa: BLE001 - must be loud, never a silent "no"
        print(f"CANNOT CLASSIFY: {exc!r}. The driver's auto-resume is disabled until "
              f"this imports.", file=sys.stderr)
        return 2

    low = text.lower()
    if any(m in low for m in _NOT_YOUR_LIMIT_MARKERS):
        # Server throttling says so in words. Reading it as exhaustion would stop a
        # healthy run and blame the subscription.
        return 1
    hit = any(m in low for m in _LIMIT_EXHAUSTED_MARKERS)
    # Belt and braces: the runners print this exact phrase when they stop cleanly on a
    # spent allowance, and it is not covered by the marker tuples above.
    hit = hit or "subscription allowance spent" in low
    if not hit:
        return 1
    print(seconds_until_reset(text) or DEFAULT_WAIT_S)
    return 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv))
