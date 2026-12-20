# Claude Opus 5.5 (subscription route, claude-opus-5-5-cc) as the raw judge (condition A),
# effort_high, on the mirrored pilot: 300 scientific + 300 general statements drawn
# from the matched arms. Run 2 of this configuration: a replicate of run 1
# (scripts/run_opus55_mirror_run1.sh; sci 20261001T164435Z + gen 20261001T163149Z), for its
# three-run standard deviation, with exactly the settings of the first run.
#
# The same request as run 1: model, condition A's prompt (23629de41e0e...), effort_high, both
# mirror files, --pilot, --workers 5, Claude CLI 2.1.286. Same text and cache
# keys, so its cache files carry run 1's file names.
# --no-document-cache: the document cache came after run 1 and would send each call as a
# stream-json turn with a cache mark, grouped by document. Off, every call goes out as one plain
# text turn in item order, as run 1's did. Check: a cache entry's `cli_argv_prompt_elided` equals
# run 1's entry of the same name.
# Run 1 ran on the Max seat; this run starts on the Team seat. The seat is not in the request or
# the cache key.
#
# Fresh --cache-dir: every replicate of this configuration has an identical cache key, so
# against run 1's cache (or the shared cache/) this run would replay run 1 silently. One cache dir
# serves both files.
#
# --workers 5: up to five `claude -p` calls at once, all drawing on one usage window
# (Opus draws on it faster than Sonnet). Rows are still written in item order.
# Two files, two src.run invocations, run in turn. Reported together afterwards with repeatable
# --items/--predictions (without --balanced: report.py refuses it on these files).
#
# Auto-resumes on a spent usage window only, classified by scripts/is_window_stop.py; any
# other non-zero exit stops the driver. It records the Claude seat it started on and refuses to
# resume on a different one (exit 4).
# No runs after 07:00 German time. This machine's clock runs on German time.
# The driver starts no leg after the next 07:00, waits out no usage window that resets after it,
# and stops a leg still running at 07:00 (its process tree, claude.exe calls included): exit 5.
# Calls in flight are lost and asked again on resume; re-invoke only when runs are allowed again.
# Each leg writes its own log. A file that finished cleanly leaves a .done marker and is skipped on
# re-invocation, so a resume never re-runs a completed file.
# Every resume leg mints a new run id and a new predictions file holding every item finished so
# far: report from the newest per file, move the rest to superseded_<date>/.
set -u
cd "$(dirname "$0")/.." 2>/dev/null || cd .
PY=.venv/Scripts/python.exe
export PYTHONIOENCODING=utf-8
RUN=2
TAG=opus55_mirror_run$RUN
CACHE=cache_run${RUN}_mirror_opus55_effort_high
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
# the next 07:00 local (German) time after now, as epoch seconds
DEADLINE=$("$PY" -c "import datetime as d
n = d.datetime.now(); t = n.replace(hour=7, minute=0, second=0, microsecond=0)
print(int((t if t > n else t + d.timedelta(days=1)).timestamp()))")
if [ -z "$DEADLINE" ]; then echo "could not compute the 07:00 deadline; not starting"; exit 1; fi

SEAT0=$(seat)
if [ -z "$SEAT0" ]; then note "=== could not read the Claude seat (claude auth status); not starting ==="; exit 4; fi
note "=== seat at start: $SEAT0 · stops by $(date -d "@$DEADLINE" '+%Y-%m-%d %H:%M') German (no runs after 07:00) ==="

for half in scientific general; do
  done_marker=logs/$TAG.$half.done
  if [ -f "$done_marker" ]; then
    note "=== $half : already DONE ($(cat "$done_marker")), skipping ==="
    continue
  fi
  tries=0
  while : ; do
    if [ "$(date +%s)" -ge "$DEADLINE" ]; then
      note "=== $half : 07:00 German reached; not starting it (no runs after 07:00). Re-invoke this driver when runs are allowed again. ==="
      exit 5
    fi
    now=$(seat)
    if [ "$now" != "$SEAT0" ]; then
      note "=== $half : the seat is now '$now', not '$SEAT0' — NOT resuming. Re-invoke this driver when the seat is right. ==="
      exit 4
    fi
    leg_log=logs/$TAG.$half.leg_$(date -u +%Y%m%dT%H%M%SZ).log
    note "=== run $RUN mirror $half (Opus 5.5 raw, condA, effort_high, 300 items, 5 workers, no document cache) : starting (attempt $((tries+1))), log $leg_log ==="
    start=$(date +%s)
    "$PY" -u -m src.run --model claude-opus-5-5-cc --condition A --sub effort_high \
        --items items/items_mirror_pilot_$half.jsonl --pilot --workers 5 --no-document-cache \
        --cache-dir "$CACHE" > "$leg_log" 2>&1 &
    pid=$!
    while kill -0 "$pid" 2>/dev/null; do
      if [ "$(date +%s)" -ge "$DEADLINE" ]; then
        wp=$(cat "/proc/$pid/winpid" 2>/dev/null)
        note "=== $half : 07:00 German reached mid-leg; stopping it (process $wp and its calls). Calls in flight are asked again on resume. ==="
        [ -n "$wp" ] && taskkill //PID "$wp" //T //F > /dev/null 2>&1
        wait "$pid" 2>/dev/null
        exit 5
      fi
      sleep 15
    done
    wait "$pid"; rc=$?; end=$(date +%s)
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
      if [ $(( $(date +%s) + wait_s )) -ge "$DEADLINE" ]; then
        note "=== $half : usage window spent after $((end-start))s; it resets after 07:00 German, so NOT waiting (no runs after 07:00). Re-invoke this driver when runs are allowed again. ==="
        exit 5
      fi
      note "=== $half : usage window spent after $((end-start))s. Waiting ${wait_s}s, then resuming. ==="
      sleep "$wait_s"; continue
    fi
    note "=== $half : STOPPED after $((end-start))s, exit $rc, classifier $cls — not a window stop, not retrying ==="
    exit 1
  done
done
note "=== run $RUN mirror : BOTH HALVES DONE ==="
exit 0
