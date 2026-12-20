# Condition BR on the final-benchmark pilot, Sonnet 5.5: replicates 1, 2 and 3 in turn. The line
# to (re-)invoke:
#
#   bash scripts/run_final_pilot_briefs_chain.sh >> logs/final_pilot_sonnet55_briefs_chain.log 2>&1
#
# Each replicate writes its own briefs into its own store and caches (scripts/run_final_pilot_briefs.sh). A replicate
# already reported is skipped, a stopped one resumes where it stopped, and the next starts only once the previous one
# exits 0. RUNS="2 3" limits it. The seat at the chain's start is held for every replicate: a different seat stops
# the chain (exit 4) until continuing on that seat is decided. It refuses to start while a replicate's driver is already running.
set -u
cd "$(dirname "$0")/.." 2>/dev/null || cd .
PY=${PY:-.venv/Scripts/python.exe}
RUNS=${RUNS:-1 2 3}
stamp () { date -u +%Y-%m-%dT%H:%M:%SZ; }
for n in $RUNS; do
  pidf=logs/final_pilot_sonnet55_briefgen_run$n.pid
  if [ -f "$pidf" ] && ps -p "$(cat "$pidf")" >/dev/null 2>&1; then
    echo "[$(stamp)] replicate $n's driver is already running (pid $(cat "$pidf")) -- not starting a second copy"
    exit 5
  fi
done
SEAT_EXPECTED=$(claude auth status --json 2>/dev/null | "$PY" -c "import json,sys
try:
    d = json.load(sys.stdin); print(d.get('email', '?'), d.get('subscriptionType', '?'))
except Exception:
    print('')")
if [ -z "$SEAT_EXPECTED" ]; then echo "[$(stamp)] could not read the Claude seat; not starting"; exit 4; fi
export SEAT_EXPECTED
echo "[$(stamp)] chain: replicates $RUNS on seat $SEAT_EXPECTED"
for n in $RUNS; do
  if [ -f "logs/final_pilot_sonnet55_effort_xhigh_briefs_run$n.reported" ] && [ -f "logs/final_pilot_sonnet55_briefgen_run$n.progress" ] \
     && grep -q "REPLICATE $n DONE" "logs/final_pilot_sonnet55_briefgen_run$n.progress"; then
    echo "[$(stamp)] replicate $n already done, skipping"; continue
  fi
  echo "[$(stamp)] replicate $n: starting"
  RUN=$n bash scripts/run_final_pilot_briefs.sh >> "logs/final_pilot_sonnet55_briefgen_run$n.driver.log" 2>&1
  rc=$?
  if [ "$rc" -ne 0 ]; then
    echo "[$(stamp)] replicate $n stopped, exit $rc (4 = the seat changed; see logs/final_pilot_sonnet55_briefgen_run$n.progress). Later replicates NOT started. Re-invoke this line to resume."
    exit "$rc"
  fi
  echo "[$(stamp)] replicate $n DONE"
done
echo "[$(stamp)] chain DONE: replicates $RUNS"
exit 0
