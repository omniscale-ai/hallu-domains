# Claude Sonnet 5.5 (subscription route, claude-sonnet-5-5-cc), condition AR (the verdict plus
# a structured audit record), effort_xhigh, on the mirrored pilot: 300
# scientific + 300 general statements drawn from the matched arms. Run 3 of this
# configuration, for the run-to-run SD. No critic pass (condition AC) follows it.
#     run 1  20260930T234450Z (sci) + 20260930T234626Z (gen)  cache_run1_mirror_sonnet55_rationale_effort_xhigh
#     run 2  (see its own driver)                              cache_run2_mirror_sonnet55_rationale_effort_xhigh
#     run 3  this one                                          cache_run3_mirror_sonnet55_rationale_effort_xhigh
#
# Same model / condition / arm / prompt (4136a18a...) / audit-record schema
# (submit_verdict_with_rationale, e8a19dfbdfbc) / item files / --workers 5 as runs 1 and 2.
#
# Fresh --cache-dir. Every replicate of this configuration has an identical cache key, so
# against run 1's or run 2's cache (or the shared cache/) this pass would replay them.
# One cache dir serves both files. Nothing in cache/ or the earlier runs' caches is touched.
#
# --workers 5: up to five `claude -p` calls at once, all drawing on one usage
# window. Rows and the audit-record sidecar are still written in item order.
# No --reasoning-dir: this route returns no thinking text, and condition AR's audit-record
# sidecar (rationales_<run_id>.jsonl, gitignored by prefix) goes to results/reasoning/.
#
# Two files, two src.run invocations, run in turn. Reported together afterwards with
# repeatable --items/--predictions (without --balanced: report.py refuses it on these
# files).
#
# Auto-resumes on a spent usage window only, classified by scripts/is_window_stop.py;
# any other non-zero exit stops the driver. Each leg writes its own log, so
# progress is visible while it runs. A file that finished cleanly leaves a .done marker
# and is skipped on re-invocation, so a resume never re-runs a completed file.
# Every resume leg mints a new run id and a new predictions file holding every item
# finished so far: report from the newest per file, move the rest to superseded_<date>/.
set -u
cd "$(dirname "$0")/.." 2>/dev/null || cd .
PY=.venv/Scripts/python.exe
export PYTHONIOENCODING=utf-8
TAG=sonnet55_rationale_mirror_run3
CACHE=cache_run3_mirror_sonnet55_rationale_effort_xhigh
PROGRESS=logs/$TAG.progress
echo $$ > logs/$TAG.pid
trap 'rm -f logs/$TAG.pid' EXIT
stamp () { date -u +%Y-%m-%dT%H:%M:%SZ; }
note () { echo "[$(stamp)] $*" | tee -a "$PROGRESS"; }

for half in scientific general; do
  done_marker=logs/$TAG.$half.done
  if [ -f "$done_marker" ]; then
    note "=== $half : already DONE ($(cat "$done_marker")), skipping ==="
    continue
  fi
  tries=0
  while : ; do
    leg_log=logs/$TAG.$half.leg_$(date -u +%Y%m%dT%H%M%SZ).log
    note "=== run 3 mirror $half (Sonnet 5.5, condAR, effort_xhigh, 300 items, 5 workers) : starting (attempt $((tries+1))), log $leg_log ==="
    start=$(date +%s)
    "$PY" -u -m src.run --model claude-sonnet-5-5-cc --condition AR --sub effort_xhigh \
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
