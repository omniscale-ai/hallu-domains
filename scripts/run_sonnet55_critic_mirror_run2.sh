# The critic (condition AC) on Claude Sonnet 5.5 (claude-sonnet-5-5-cc), effort_xhigh,
# over RUN 2 of Sonnet 5.5's condition-AR pass on the mirrored pilot:
#     first pass  scientific 20261001T001353Z_condAR_effort_xhigh
#                 general    20261001T002456Z_condAR_effort_xhigh
# The critic sees the source, the statement, the question and the first pass's verdict + audit
# record, and answers whether that verdict was right. Same effort as the first pass, as in the
# Sonnet 5 critic run.
# One-statement shape probe first: 20261001T001522Z (clean; critic prompt ea6085aa..., the
# same as the Sonnet 5 critic run 20260823T142132Z).
#
# --item-ids-from does double duty: it pins the item set and names the first pass. Each half
# points at that half's newest AR predictions file; the audit records are found by search as
# rationales_<run_id>.jsonl under results/ (300 rows each, checked).
# Fresh --cache-dir, one per critic run, so each critic run is its own measurement and its
# cache can be checked 1:1 against its scored statements.
#
# --workers 5. Two files, two src.run invocations, run in turn.
#
# No wait on a spent usage window: the critic runs only while usage window is left. A window
# stop ends this driver with exit 3, so a chained critic run after it
# does not start. Re-invoke this driver to resume: finished statements come from the cache, and
# a half with a .done marker is skipped.
set -u
cd "$(dirname "$0")/.." 2>/dev/null || cd .
PY=.venv/Scripts/python.exe
export PYTHONIOENCODING=utf-8
TAG=sonnet55_critic_mirror_run2
CACHE=cache_run2_mirror_sonnet55_critic_effort_xhigh
FIRST_PASS_scientific=results/predictions/predictions_20261001T001353Z_condAR_effort_xhigh.jsonl
FIRST_PASS_general=results/predictions/predictions_20261001T002456Z_condAR_effort_xhigh.jsonl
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
  first_pass_var=FIRST_PASS_$half
  first_pass=${!first_pass_var}
  [ -f "$first_pass" ] || { note "=== $half : first pass $first_pass MISSING, stopping ==="; exit 1; }
  leg_log=logs/$TAG.$half.leg_$(date -u +%Y%m%dT%H%M%SZ).log
  note "=== critic run 2 mirror $half (Sonnet 5.5, condAC, effort_xhigh, 300 items, 5 workers, first pass $(basename "$first_pass")) : starting, log $leg_log ==="
  start=$(date +%s)
  "$PY" -u -m src.run --model claude-sonnet-5-5-cc --condition AC --sub effort_xhigh \
      --items items/items_mirror_pilot_$half.jsonl --item-ids-from "$first_pass" \
      --pilot --workers 5 --cache-dir "$CACHE" > "$leg_log" 2>&1
  rc=$?; end=$(date +%s)
  if [ "$rc" -eq 0 ]; then
    stamp > "$done_marker"
    note "=== $half : DONE in $((end-start))s ==="
    continue
  fi
  "$PY" scripts/is_window_stop.py "$leg_log" > /dev/null; cls=$?
  if [ "$cls" -eq 0 ]; then
    note "=== $half : usage window spent after $((end-start))s. NOT waiting (critic runs only while the window lasts); stopping ==="
    exit 3
  fi
  note "=== $half : STOPPED after $((end-start))s, exit $rc, classifier $cls — not a window stop ==="
  exit 1
done
note "=== critic run 2 mirror : BOTH HALVES DONE ==="
exit 0
