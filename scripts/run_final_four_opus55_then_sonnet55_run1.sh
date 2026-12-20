# Plain Opus 5.5, then plain Sonnet 5.5, on the final matched benchmark: condition AN (the lenient + list prompt),
# effort_high, 5 workers, run 1 each, Sonnet right after Opus. The line to (re-)invoke:
#
#   bash scripts/run_final_four_opus55_then_sonnet55_run1.sh >> logs/final_four_opus55_then_sonnet55_run1.chain.log 2>&1
#
# Each configuration is one scripts/run_final_benchmark.sh run (both halves, one fresh cache, --check-run, one
# report). A spent usage window is waited out inside that driver (scripts/is_window_stop.py) and the run resumes by
# itself; nothing here waits. A configuration already reported is skipped, so re-invoking this line resumes whichever
# one is unfinished, from its own cache.
# Opus first. Sonnet starts when Opus's driver exits, also when Opus stopped on something other than a seat change
# or Ctrl-C: the queue keeps moving through an unattended night, and Opus resumes on the next invocation.
# The seat at the chain's start is held: a different seat stops the chain (exit 4) before a driver could record the
# new seat as its own (a Claude run never continues on another seat without explicit permission for that run).
set -u
cd "$(dirname "$0")/.." 2>/dev/null || cd .
PY=${PY:-.venv/Scripts/python.exe}
export PYTHONIOENCODING=utf-8
RUN=1
SUB=effort_high
CONFIGS="claude-opus-5-5-cc:opus55 claude-sonnet-5-5-cc:sonnet55"
# src/final_benchmark.refused_run is asked for each run before anything is read or written.
for config in $CONFIGS; do
  REFUSAL=$("$PY" -c "from src.final_benchmark import refused_run; print(refused_run('${config%%:*}', 'final', '$RUN') or '')") \
    || { echo "could not read src/final_benchmark.refused_run; not starting"; exit 2; }
  if [ -n "$REFUSAL" ]; then echo "$REFUSAL Not starting."; exit 2; fi
done
stamp () { date -u +%Y-%m-%dT%H:%M:%SZ; }
seat () { claude auth status --json 2>/dev/null | "$PY" -c "import json,sys
try:
    d = json.load(sys.stdin); print(d.get('email', '?'), d.get('subscriptionType', '?'))
except Exception:
    print('')"; }
seat_read () {   # an unreadable seat is read again before it counts as a change
  local s="" i
  for i in 1 2 3; do s=$(seat); [ -n "$s" ] && break; sleep 20; done
  echo "$s"
}
tag_of () { echo "final_four_${1}_${SUB}_lenient2_run${RUN}"; }   # the driver's own TAG for a lenient run

for cfg in $CONFIGS; do
  pidf=logs/$(tag_of "${cfg##*:}").pid
  if [ -f "$pidf" ] && ps -p "$(cat "$pidf")" >/dev/null 2>&1; then
    echo "[$(stamp)] $(tag_of "${cfg##*:}")'s driver is already running (pid $(cat "$pidf")): not starting a second copy"
    exit 5
  fi
done
SEAT0=$(seat_read)
if [ -z "$SEAT0" ]; then echo "[$(stamp)] could not read the Claude seat; not starting"; exit 4; fi
echo "[$(stamp)] chain: opus55 then sonnet55, $SUB, condAN (lenient + list), run $RUN, on seat $SEAT0"

last=0
for cfg in $CONFIGS; do
  model=${cfg%%:*}; slug=${cfg##*:}; tag=$(tag_of "$slug")
  if [ -f "logs/$tag.reported" ]; then
    echo "[$(stamp)] $slug: already reported ($(cat "logs/$tag.reported")), skipping"; continue
  fi
  now=$(seat_read)
  if [ "$now" != "$SEAT0" ]; then
    echo "[$(stamp)] the seat is now '$now', not '$SEAT0': $slug NOT started. Re-invoke when the seat is right."
    exit 4
  fi
  echo "[$(stamp)] $slug ($model): starting -> logs/$tag.driver.log (progress: logs/$tag.progress)"
  RUN=$RUN MODEL=$model SUB=$SUB MODEL_SLUG=$slug bash scripts/run_final_benchmark.sh >> "logs/$tag.driver.log" 2>&1
  rc=$?
  if [ "$rc" -eq 0 ]; then echo "[$(stamp)] $slug DONE and reported"; continue; fi
  if [ "$rc" -eq 4 ] || [ "$rc" -eq 130 ]; then
    echo "[$(stamp)] $slug stopped, exit $rc (4 = the seat changed, 130 = interrupted): the chain stops. Re-invoke this line to resume."
    exit "$rc"
  fi
  echo "[$(stamp)] $slug stopped, exit $rc (see logs/$tag.progress): moving on. Re-invoke this line to resume it."
  last=$rc
done
echo "[$(stamp)] chain finished (last non-zero driver exit: $last)"
exit "$last"
