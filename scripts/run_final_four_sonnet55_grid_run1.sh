# The big pilot's queue is scripts/run_final_bigpilot_sonnet55_grid_run1.sh.
# The six remaining Sonnet 5.5 configurations on the final matched benchmark, run 1 each, in the order of
# the run plan:
#
#   step               configuration                 how                                                       gate
#   wrapper            + Wrapper                     RC: triplet extraction, joint(5) checks, effort_high       -
#   wrapper_claim_fix  + Wrapper (claim fix)         the same + --claim-context                                 -
#   rationale          + Rationale                   ARN, effort_xhigh                                          rationale
#   critic             + Rationale + Critic          ACN, effort_xhigh, over the rationale step's answers       critic
#   summary_graph      + Summary Graph + Document    graph effort_medium, judge effort_high, JUDGES=SGD          summary_graph
#   briefs             + Briefs (xhigh)              scripts/run_final_four_briefs.sh (briefs, then BRN judge)   briefs
#
# The line to (re-)invoke:
#   bash scripts/run_final_four_sonnet55_grid_run1.sh >> logs/final_four_sonnet55_grid_run1.chain.log 2>&1
#
# Each step is one scripts/run_final_benchmark.sh run (both halves, one fresh cache, --check-run, one report); the
# briefs step goes through its own driver, which calls that one for the judge. A spent usage window is waited out
# inside the driver and the run resumes by itself. A step already reported is skipped, so re-invoking this line resumes
# the unfinished one from its own cache.
# Each step runs a snapshot of its driver, copied into logs/ when the step starts. bash reads a script as it runs it,
#   so editing a driver while an instance of it is running can make that instance execute the wrong lines; with the
#   snapshot, the drivers can be edited while an earlier step runs (the summary-graph step needs a driver change).
# A step whose prompt has never been sent waits for its gate, logs/final_four_sonnet55_grid_run1.gate_<step>,
#   created by hand only after a probe of that configuration on one or two statements came back clean. Polled every
#   5 minutes for up to 24 hours; then the chain stops (exit 7) and this line resumes it.
# The critic step needs the rationale step reported. Its first pass is the rationale run's newest predictions file per
#   half (read off its newest leg log, as the driver's report does), and every statement the rationale run left without
#   a verdict (a refusal, a time-limit skip) goes into SKIP_ITEMS: the critic refuses a first-pass gap it was not told
#   about, and such a statement is recorded with no call.
# A step that stops on anything but a seat change (exit 4) or Ctrl-C (130) does not stop the queue: the next step
# starts, and the stopped one resumes on the next invocation. The seat at the chain's start is held: a different seat
# stops the chain before a driver could record the new seat as its own.
set -u
cd "$(dirname "$0")/.." 2>/dev/null || cd .
PY=${PY:-.venv/Scripts/python.exe}
export PYTHONIOENCODING=utf-8
RUN=1
MODEL=claude-sonnet-5-5-cc
# src/final_benchmark.refused_run is asked before anything is read or written.
REFUSAL=$("$PY" -c "from src.final_benchmark import refused_run; print(refused_run('$MODEL', 'final', '$RUN') or '')") \
  || { echo "could not read src/final_benchmark.refused_run; not starting"; exit 2; }
if [ -n "$REFUSAL" ]; then
  echo "$REFUSAL The big pilot's queue is scripts/run_final_bigpilot_sonnet55_grid_run1.sh. Not starting."; exit 2
fi
SLUG=sonnet55
CHAIN=final_four_${SLUG}_grid_run${RUN}
STEPS="wrapper wrapper_claim_fix rationale critic summary_graph briefs"
GATE_POLL_S=${GATE_POLL_S:-300}
GATE_MAX_POLLS=${GATE_MAX_POLLS:-288}
mkdir -p logs
stamp () { date -u +%Y-%m-%dT%H:%M:%SZ; }
say () { echo "[$(stamp)] $*"; }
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
tag_of () {      # the driver's own TAG for each step (a lenient run's LABEL carries _lenient2)
  case "$1" in
    wrapper)           echo "final_four_${SLUG}_refchecker_joint5_effort_high_run${RUN}" ;;
    wrapper_claim_fix) echo "final_four_${SLUG}_refchecker_joint5ctx_effort_high_run${RUN}" ;;
    rationale)         echo "final_four_${SLUG}_effort_xhigh_rationale_lenient2_run${RUN}" ;;
    critic)            echo "final_four_${SLUG}_effort_xhigh_critic_lenient2_run${RUN}" ;;
    summary_graph)     echo "final_four_${SLUG}_summary_graph_lenient2_run${RUN}" ;;
    briefs)            echo "final_four_${SLUG}_effort_xhigh_briefs_lenient2_run${RUN}" ;;
  esac
}
gate_of () { case "$1" in rationale|critic|summary_graph|briefs) echo "logs/$CHAIN.gate_$1" ;; esac; }
alive () { [ -f "$1" ] && ps -p "$(cat "$1")" >/dev/null 2>&1; }
snapshot () {    # $1 = driver, $2 = tag: a private copy in logs/ (its cd "$(dirname "$0")/.." lands on the repo root)
  local snap="logs/$2.$(basename "$1" .sh)_snapshot.sh"
  cp "$1" "$snap" && echo "$snap"
}
newest_predictions () {   # $1 = tag, $2 = half: the predictions file of that half's newest leg
  local log
  log=$(ls -t logs/"$1".$2.leg_*.log 2>/dev/null | head -1)
  [ -n "$log" ] && grep -h "^predictions      :" "$log" | tail -1 | sed 's/^predictions      : //' | tr -d '\r'
}

if alive "logs/$CHAIN.pid"; then say "this chain is already running (pid $(cat "logs/$CHAIN.pid")): not starting a second copy"; exit 5; fi
for step in $STEPS; do
  if alive "logs/$(tag_of "$step").pid"; then
    say "$(tag_of "$step")'s driver is already running (pid $(cat "logs/$(tag_of "$step").pid")): not starting a second copy"
    exit 5
  fi
done
if alive "logs/final_four_${SLUG}_briefgen_run${RUN}.pid"; then say "the briefs driver is already running: not starting a second copy"; exit 5; fi
echo $$ > "logs/$CHAIN.pid"
trap 'rm -f "logs/$CHAIN.pid"' EXIT
SEAT0=$(seat_read)
if [ -z "$SEAT0" ]; then say "could not read the Claude seat; not starting"; exit 4; fi
say "chain: Sonnet 5.5, run $RUN, steps $STEPS, on seat $SEAT0"

run_step () {    # $1 = step: runs it, returns the driver's exit code (8 = a dependency missing, 9 = no snapshot)
  local step=$1 tag snap rtag ps pg skips
  tag=$(tag_of "$step")
  case "$step" in
    wrapper|wrapper_claim_fix)
      local label=refchecker_joint5_effort_high extra="--pilot --detector refchecker --claim-format triplet --joint"
      if [ "$step" = wrapper_claim_fix ]; then label=refchecker_joint5ctx_effort_high; extra="$extra --claim-context"; fi
      snap=$(snapshot scripts/run_final_benchmark.sh "$tag") || return 9
      RUN=$RUN MODEL=$MODEL SUB=effort_high MODEL_SLUG=$SLUG COND=RC LABEL=$label EXTRA="$extra" \
        bash "$snap" >> "logs/$tag.driver.log" 2>&1
      return $? ;;
    rationale)
      snap=$(snapshot scripts/run_final_benchmark.sh "$tag") || return 9
      RUN=$RUN MODEL=$MODEL SUB=effort_xhigh MODEL_SLUG=$SLUG COND=ARN LABEL=effort_xhigh_rationale \
        bash "$snap" >> "logs/$tag.driver.log" 2>&1
      return $? ;;
    critic)
      rtag=$(tag_of rationale)
      if [ ! -f "logs/$rtag.reported" ]; then say "critic: the rationale run ($rtag) is not reported yet; not started"; return 8; fi
      ps=$(newest_predictions "$rtag" scientific); pg=$(newest_predictions "$rtag" general)
      if [ -z "$ps" ] || [ -z "$pg" ] || [ ! -f "$ps" ] || [ ! -f "$pg" ]; then
        say "critic: could not find the rationale run's predictions ('$ps', '$pg'); not started"; return 8
      fi
      skips=$("$PY" -c "import json,sys
ok = {'supported', 'contradicted', 'not_mentioned'}
bad = []
for p in sys.argv[1:]:
    with open(p, encoding='utf-8') as f:
        for line in f:
            if line.strip():
                r = json.loads(line)
                if r.get('pred_3class') not in ok:
                    bad.append(r['item_id'])
print(' '.join(bad))" "$ps" "$pg") || { say "critic: could not read the rationale run's predictions; not started"; return 8; }
      say "critic: first pass $ps + $pg; statements with no first-pass verdict, recorded with no call: $(echo $skips | wc -w) (${skips:-none})"
      snap=$(snapshot scripts/run_final_benchmark.sh "$tag") || return 9
      RUN=$RUN MODEL=$MODEL SUB=effort_xhigh MODEL_SLUG=$SLUG COND=ACN LABEL=effort_xhigh_critic \
        ITEM_IDS_FROM_scientific="$ps" ITEM_IDS_FROM_general="$pg" SKIP_ITEMS="$skips" \
        bash "$snap" >> "logs/$tag.driver.log" 2>&1
      return $? ;;
    summary_graph)
      snap=$(snapshot scripts/run_final_benchmark.sh "$tag") || return 9
      RUN=$RUN MODEL=$MODEL SUB=effort_high GEN_SUB=effort_medium MODEL_SLUG=$SLUG SUMMARY_GRAPH=1 JUDGES=SGD \
        bash "$snap" >> "logs/$tag.driver.log" 2>&1
      return $? ;;
    briefs)
      if [ ! -f scripts/run_final_four_briefs.sh ]; then say "briefs: scripts/run_final_four_briefs.sh does not exist yet; not started"; return 8; fi
      snap=$(snapshot scripts/run_final_four_briefs.sh "final_four_${SLUG}_briefgen_run${RUN}") || return 9
      RUN=$RUN SEAT_EXPECTED="$SEAT0" bash "$snap" >> "logs/final_four_${SLUG}_briefgen_run${RUN}.driver.log" 2>&1
      return $? ;;
  esac
  say "unknown step $step"; return 2
}

last=0
for step in $STEPS; do
  tag=$(tag_of "$step")
  if [ -f "logs/$tag.reported" ]; then say "$step: already reported ($(cat "logs/$tag.reported")), skipping"; continue; fi
  gate=$(gate_of "$step")
  if [ -n "$gate" ] && [ ! -f "$gate" ]; then
    say "$step: waiting for its gate $gate (created once its probe came back clean)"
    polls=0
    while [ ! -f "$gate" ]; do
      polls=$((polls+1))
      if [ "$polls" -gt "$GATE_MAX_POLLS" ]; then
        say "$step: no gate after $((GATE_MAX_POLLS * GATE_POLL_S / 3600)) h; the chain stops here. Re-invoke this line once the gate is there."
        exit 7
      fi
      sleep "$GATE_POLL_S"
    done
    say "$step: gate found ($(cat "$gate" 2>/dev/null | head -1))"
  fi
  now=$(seat_read)
  if [ "$now" != "$SEAT0" ]; then
    say "the seat is now '$now', not '$SEAT0': $step NOT started. Re-invoke when the seat is right."
    exit 4
  fi
  say "$step: starting -> logs/$tag.driver.log (progress: logs/$tag.progress)"
  run_step "$step"
  rc=$?
  if [ "$rc" -eq 0 ]; then say "$step DONE and reported"; continue; fi
  if [ "$rc" -eq 4 ] || [ "$rc" -eq 130 ]; then
    say "$step stopped, exit $rc (4 = the seat changed, 130 = interrupted): the chain stops. Re-invoke this line to resume."
    exit "$rc"
  fi
  say "$step stopped, exit $rc (see logs/$tag.progress): moving on. Re-invoke this line to resume it."
  last=$rc
done
say "chain finished (last non-zero step exit: $last)"
exit "$last"
