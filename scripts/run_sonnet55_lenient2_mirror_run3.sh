# Raw Claude Sonnet 5.5 (subscription route, claude-sonnet-5-5-cc) with the third raw-detector
# prompt (condition AN: the lenient prompt AL plus an explicit "Do not use the verdict
# not_mentioned for:" list),
# effort_high, on the mirrored pilot: 300 scientific + 300 general statements. Run 3 of this
# configuration, a replicate of run 1 (sci 20261005T151908Z + gen 20261005T152243Z,
# scripts/run_sonnet55_lenient2_mirror_run1.sh), so that AN gets a three-run SD to set beside
# condition A's. Run 2 is scripts/run_sonnet55_lenient2_mirror_run2.sh, chained
# before this one:
#   bash scripts/run_sonnet55_lenient2_mirror_run2.sh >> logs/sonnet55_lenient2_mirror_run2.driver.log 2>&1 && bash scripts/run_sonnet55_lenient2_mirror_run3.sh >> logs/sonnet55_lenient2_mirror_run3.driver.log 2>&1
#
# Same model, condition, prompt (c43131bf...), arm, items, workers and Claude Code CLI (2.1.286) as
# run 1. One thing differs, set by the pipeline rather than by this run: with the document cache,
# each statement goes to the CLI as stream-json with its document marked for the prompt cache, and
# statements sharing a document run one after another on one worker. Same text, same cache keys.
#
# Fresh --cache-dir, never run 1's or run 2's: one per run of this configuration; it serves both
#   mirror files. Against run 1's cache every statement would be served from disk and the SD read 0.
# --workers 5, all drawing on one usage window. Rows are written in item order.
# Two files, two src.run invocations, run in turn, reported together afterwards.
#
# Auto-resumes on a spent usage window only (scripts/is_window_stop.py); any other
# non-zero exit stops the driver. Records the Claude seat it started on and refuses to resume
# on a different one (exit 4). A finished file leaves a .done marker and is skipped on
# re-invocation. Every resume leg mints a new run id: report from the newest per file.
set -u
cd "$(dirname "$0")/.." 2>/dev/null || cd .
PY=.venv/Scripts/python.exe
export PYTHONIOENCODING=utf-8
TAG=sonnet55_lenient2_mirror_run3
CACHE=cache_run3_mirror_sonnet55_lenient2_effort_high
PROGRESS=logs/$TAG.progress
echo $$ > logs/$TAG.pid
trap 'rm -f logs/$TAG.pid' EXIT
stamp () { date -u +%Y-%m-%dT%H:%M:%SZ; }
note () { echo "[$(stamp)] $*" | tee -a "$PROGRESS"; }
seat () { claude auth status --json 2>/dev/null | "$PY" -c "import json,sys
try:
    d = json.load(sys.stdin); print(d.get('email', '?'), d.get('subscriptionType', '?'))
except Exception:
    print('')"; }

SEAT0=$(seat)
if [ -z "$SEAT0" ]; then note "=== could not read the Claude seat (claude auth status); not starting ==="; exit 4; fi
note "=== seat at start: $SEAT0 ==="

for half in scientific general; do
  done_marker=logs/$TAG.$half.done
  if [ -f "$done_marker" ]; then
    note "=== $half : already DONE ($(cat "$done_marker")), skipping ==="
    continue
  fi
  tries=0
  while : ; do
    now=$(seat)
    if [ "$now" != "$SEAT0" ]; then
      note "=== $half : the seat is now '$now', not '$SEAT0' — NOT resuming. Re-invoke this driver when the seat is right. ==="
      exit 4
    fi
    leg_log=logs/$TAG.$half.leg_$(date -u +%Y%m%dT%H%M%SZ).log
    note "=== run 3 mirror $half (Sonnet 5.5 raw, condAN third prompt, effort_high, 300 items, 5 workers) : starting (attempt $((tries+1))), log $leg_log ==="
    start=$(date +%s)
    "$PY" -u -m src.run --model claude-sonnet-5-5-cc --condition AN --sub effort_high \
        --items items/items_mirror_pilot_$half.jsonl --pilot --workers 5 \
        --cache-dir "$CACHE" > "$leg_log" 2>&1
    rc=$?; end=$(date +%s)
    if [ "$rc" -eq 0 ]; then
      stamp > "$done_marker"
      note "=== $half : DONE in $((end-start))s ==="
      break
    fi
    wait_s=$("$PY" scripts/is_window_stop.py "$leg_log"); cls=$?
    if [ "$cls" -eq 0 ]; then
      tries=$((tries+1))
      [ "$tries" -ge 48 ] && { note "=== $half : window still spent after $tries waits; stopping ==="; exit 1; }
      : "${wait_s:=900}"
      note "=== $half : usage window spent after $((end-start))s. Waiting ${wait_s}s, then resuming. ==="
      sleep "$wait_s"; continue
    fi
    note "=== $half : STOPPED after $((end-start))s, exit $rc, classifier $cls — not a window stop, not retrying ==="
    exit 1
  done
done
note "=== run 3 mirror : BOTH HALVES DONE ==="
exit 0
