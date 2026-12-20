# Plain Claude Sonnet 5.5 (subscription route, claude-sonnet-5-5-cc) with the original prompt
# (condition A, prompt 23629de4...), effort_high, on the original balanced pilot
# (items/items_pilot.jsonl: 300 ClimateCheck + 300 TRIVIA+, a third of each truly silent).
# Run 1 of this configuration.
#
# Its ClimateCheck half is the test-split side of the train-2025 contamination check
# (scripts/run_sonnet55_cc2025_run1.sh; python -m analysis.paired_contamination_delta --contrast sonnet55-cc2025).
# It also gave this pilot a same-model baseline: Sonnet 5.5 had run here only with the lenient prompt
# (condition AN), so the only condition-A comparison changed the model too. Same model, arm, items,
# CLI (2.1.286), seat and --workers 5 as that run; only the prompt differs.
# src.run now runs this pilot only when ALLOW_PILOTS=og is set: export it before re-running this driver.
#
# Use a fresh --cache-dir. Condition A on Sonnet 5.5 already has mirrored-pilot caches, and this pilot
# shares 75 statements with the mirrored pilot; a fresh directory keeps this run's answers its own.
# --workers 5, all drawing on one usage window. Rows are written in item order.
# One item file, one src.run invocation; report it with --balanced.
#
# Auto-resumes on a spent usage window only (scripts/is_window_stop.py); any other
# non-zero exit stops the driver. Records the Claude seat it started on and refuses to resume
# on a different one (exit 4). A finished run leaves a .done marker and is skipped on
# re-invocation. Every resume leg mints a new run id: report from the newest.
set -u
cd "$(dirname "$0")/.." 2>/dev/null || cd .
PY=.venv/Scripts/python.exe
export PYTHONIOENCODING=utf-8
TAG=sonnet55_og_pilot_run1
CACHE=cache_run1_og_pilot_sonnet55_effort_high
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

done_marker=logs/$TAG.done
if [ -f "$done_marker" ]; then
  note "=== already DONE ($(cat "$done_marker")), nothing to do ==="
  exit 0
fi
tries=0
while : ; do
  now=$(seat)
  if [ "$now" != "$SEAT0" ]; then
    note "=== the seat is now '$now', not '$SEAT0' — NOT resuming. Re-invoke this driver when the seat is right. ==="
    exit 4
  fi
  leg_log=logs/$TAG.leg_$(date -u +%Y%m%dT%H%M%SZ).log
  note "=== run 1 OG pilot (Sonnet 5.5 raw, condA original prompt, effort_high, 600 items, 5 workers) : starting (attempt $((tries+1))), log $leg_log ==="
  start=$(date +%s)
  "$PY" -u -m src.run --model claude-sonnet-5-5-cc --condition A --sub effort_high \
      --items items/items_pilot.jsonl --pilot --workers 5 \
      --cache-dir "$CACHE" > "$leg_log" 2>&1
  rc=$?; end=$(date +%s)
  if [ "$rc" -eq 0 ]; then
    stamp > "$done_marker"
    note "=== DONE in $((end-start))s ==="
    break
  fi
  wait_s=$("$PY" scripts/is_window_stop.py "$leg_log"); cls=$?
  if [ "$cls" -eq 0 ]; then
    tries=$((tries+1))
    [ "$tries" -ge 48 ] && { note "=== window still spent after $tries waits; stopping ==="; exit 1; }
    : "${wait_s:=900}"
    note "=== usage window spent after $((end-start))s. Waiting ${wait_s}s, then resuming. ==="
    sleep "$wait_s"; continue
  fi
  note "=== STOPPED after $((end-start))s, exit $rc, classifier $cls — not a window stop, not retrying ==="
  exit 1
done
exit 0
