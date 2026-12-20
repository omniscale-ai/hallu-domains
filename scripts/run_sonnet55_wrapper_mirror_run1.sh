# Claude Sonnet 5.5 (subscription route, claude-sonnet-5-5-cc) + the RefChecker wrapper
# (condition RC): triplet extraction, joint(5) check, no --claim-context,
# effort_high, on the mirrored pilot: 300 scientific + 300 general statements drawn
# from the matched arms. Run 1 of this configuration.
#
# Same detector settings / arm / prompt (3d75031fd0f8...) as the Sonnet 5 run the benchmarks
# page calls "Sonnet + Wrapper", 20260916T174957Z, on the balanced pilot. The model
# and the item set differ, so that run is not a replicate of this one. Sonnet 5.5's
# effort levels are recalibrated from Sonnet 5: same --effort flag, not the same depth.
# The one-statement shape probe 20261001T145328Z (balanced pilot, its own cache
# cache_probe_sonnet55_wrapper_effort_high): 2 calls, served claude-sonnet-5-5, extraction
# sent as prose, check returned via StructuredOutput, 0 parse failures, side tokens 0.
#
# Fresh --cache-dir. The mirror's item_ids are the arms', and every replicate of this
# configuration has an identical cache key, so against a shared cache a later pass would
# replay this one silently. One cache dir serves both files. Nothing in cache/ is touched.
#
# --workers 5: a worker takes a whole statement (its extraction, then its
# check calls, in order), so up to five statements are in flight at once, all drawing on
# one usage window. Rows and sidecars are still written in item order. The first leg
# (20261001T145448Z) ran one at a time until it was stopped to switch to 5 workers; the
# resume serves its cached answers.
# No --reasoning-dir: this route returns no thinking text; the extracted triplets
# (claims_<run_id>.jsonl, gitignored by prefix) go to results/reasoning/.
#
# Two files, two src.run invocations, run in turn. Reported together afterwards with
# repeatable --items/--predictions (without --balanced: report.py refuses it on these
# files).
#
# Auto-resumes on a spent usage window only, classified by scripts/is_window_stop.py;
# any other non-zero exit stops the driver. It also records the Claude seat it
# started on and refuses to resume on a different one (exit 4): a wait can outlast a seat
# switch, and a run is not to carry on onto another seat unasked.
# Each leg writes its own log. A file that finished cleanly leaves a .done marker and is
# skipped on re-invocation, so a resume never re-runs a completed file.
# Every resume leg mints a new run id and a new predictions file holding every item
# finished so far: report from the newest per file, move the rest to superseded_<date>/.
set -u
cd "$(dirname "$0")/.." 2>/dev/null || cd .
PY=.venv/Scripts/python.exe
export PYTHONIOENCODING=utf-8
TAG=sonnet55_wrapper_mirror_run1
CACHE=cache_run1_mirror_sonnet55_wrapper_effort_high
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
    note "=== run 1 mirror $half (Sonnet 5.5 + Wrapper, condRC, joint5 triplet, effort_high, 300 items, 5 workers) : starting (attempt $((tries+1))), log $leg_log ==="
    start=$(date +%s)
    "$PY" -u -m src.run --model claude-sonnet-5-5-cc --detector refchecker \
        --claim-format triplet --joint --sub effort_high \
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
note "=== run 1 mirror : BOTH HALVES DONE ==="
exit 0
