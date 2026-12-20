# Plain Claude Sonnet 5.5 (subscription route, claude-sonnet-5-5-cc), condition A (the original prompt),
# effort_high, on the two train-2025 exposure probes (draw 1, 299 statements; draw 2, 300, of which 20 were
# topped up from neighbouring length bins): ClimateCheck training statements whose gold labels went public on
# 1 Apr 2025, matched label by label on abstract-length deciles to the 300 ClimateCheck test statements of the
# original pilot (items_pilot.jsonl; labels public 19 Jun 2026). Run 1 of this configuration.
#
# The comparison it exists for: this run against the ClimateCheck half of 20261005T160540Z_condA_effort_high
# (Sonnet 5.5, condition A, effort_high, items_pilot.jsonl). Same model, route, arm and prompt (23629de41e0e),
# so the statements are the only thing that differs; earlier Nemotron runs of these draws used the same items
# and prompt.
#   python -m analysis.paired_contamination_delta --contrast sonnet55-cc2025
#
# Use a fresh --cache-dir, one for both draws: a run of a configuration that ran before has the same cache
# keys, so a shared cache would serve the earlier answers. The draws are pair-disjoint, so no item id repeats.
# Never add --limit: the files carry no strata.arm, so run.py will not refuse it, and
# stratified_subsample would undo the label x length matching. Run the whole files.
# Report with --balanced (100 per label by construction), into results/contamination/.
#
# Auto-resumes on a spent usage window only, as classified by scripts/is_window_stop.py; any other
# non-zero exit stops the driver. It never resumes on a seat other than the one it started on (exit 4:
# re-invoke it once the seat is right). Each leg writes its own log; a finished draw leaves a .done marker
# and is skipped on re-invocation.
# Every resume leg mints a new run id and a new predictions file holding every item finished so far:
# report from the newest (src.run moves the earlier legs to results/predictions/superseded_<date>/).
# To run it in the background, make the driver itself the background job (a `nohup ... &` inside another
# background job can be killed with it), and never end the launch line with `; echo ...`: that hides the
# driver's exit code.
set -u
cd "$(dirname "$0")/.." 2>/dev/null || cd .
PY=.venv/Scripts/python.exe
export PYTHONIOENCODING=utf-8
TAG=sonnet55_cc2025_run1
CACHE=cache_run1_cc2025_sonnet55_effort_high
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
if [ -z "$SEAT0" ]; then note "=== could not read the Claude seat; not starting ==="; exit 4; fi
note "=== seat at start: $SEAT0 ==="

for spec in "draw1:items/items_contamination_cc2025.jsonl:299" "draw2:items/items_contamination_cc2025_draw2.jsonl:300"; do
  draw=${spec%%:*}; rest=${spec#*:}; items=${rest%%:*}; n=${rest#*:}
  done_marker=logs/$TAG.$draw.done
  if [ -f "$done_marker" ]; then note "=== $draw : already DONE ($(cat "$done_marker")), skipping ==="; continue; fi
  tries=0
  while : ; do
    if [ "$(seat)" != "$SEAT0" ]; then
      note "=== $draw : the seat is now '$(seat)', not '$SEAT0'. NOT resuming; re-invoke when the seat is right. ==="
      exit 4
    fi
    leg_log=logs/$TAG.$draw.leg_$(date -u +%Y%m%dT%H%M%SZ).log
    note "=== $draw (Sonnet 5.5, condA, effort_high, $n items): starting (attempt $((tries+1))), log $leg_log ==="
    start=$(date +%s)
    "$PY" -u -m src.run --model claude-sonnet-5-5-cc --condition A --sub effort_high \
        --items "$items" --pilot --workers 5 \
        --cache-dir "$CACHE" > "$leg_log" 2>&1
    rc=$?; end=$(date +%s)
    if [ "$rc" -eq 0 ]; then
      stamp > "$done_marker"
      note "=== $draw : DONE in $((end-start))s ==="
      break
    fi
    wait_s=$("$PY" scripts/is_window_stop.py "$leg_log"); cls=$?
    if [ "$cls" -eq 0 ]; then
      tries=$((tries+1))
      [ "$tries" -ge 48 ] && { note "=== $draw : window still spent after $tries waits; stopping ==="; exit 1; }
      : "${wait_s:=900}"
      note "=== $draw : usage window spent after $((end-start))s. Waiting ${wait_s}s, then resuming. ==="
      sleep "$wait_s"; continue
    fi
    note "=== $draw : STOPPED after $((end-start))s, exit $rc, classifier $cls — not a window stop, not retrying ==="
    exit 1
  done
done
note "=== both draws DONE ==="
