# The remaining Sonnet 5.5 configurations on the big pilot (the statement set the paper reports), run 1 each, on
# the Claude Code CLI, in one queue (modelled on scripts/run_final_four_sonnet55_grid_run1.sh):
#
#   step               configuration                 how                                                       gate
#   wrapper_claimfix   + Wrapper (claim fix)         only when named in STEPS: the paused CLI run's 519               -
#                                                    big-pilot answers are kept and the other 451 asked here, on the
#                                                    CLI, by scripts/run_final_bigpilot_continue_claimfix.sh
#                                                    (MODEL=claude-sonnet-5-5-cc), both parts reported together
#   rationale          + Rationale                   ARN, effort_xhigh                                          rationale
#   critic             + Rationale + Critic          ACN, effort_xhigh, over the rationale step's answers       critic
#   summary_graph      + Summary Graph + Document    graph effort_medium, judge effort_high, JUDGES=SGD          summary_graph
#   briefs             + Briefs (xhigh)              scripts/run_final_bigpilot_briefs.sh (briefs seeded from     briefs
#                                                    SEED_STORE, then the BRN judge)
#
# Not in the queue, because reuse covers them with no call (src.bigpilot_reuse): plain Sonnet 5.5 and + Wrapper are
# their full CLI runs cut to the big pilot (`python -m src.bigpilot_reuse --report sonnet55:plain` / `sonnet55:wrapper`
# write their tables); plain Opus 5.5 likewise (`opus55:plain`). The dry run says so.
# + Wrapper (claim fix) is not in the default steps: by default it is continued on the Anthropic API, mixed with the CLI
# answers: `MODEL=claude-sonnet-5-5-api CAP_USD=<cap> bash scripts/run_final_bigpilot_continue_claimfix.sh`,
# or the API grid's Sonnet 5.5 run 1 on the big pilot (its wrapper_claimfix step is that continuation). It can be
# continued on the CLI instead: name wrapper_claimfix in STEPS.
# One route per configuration: a step whose configuration was started on the Anthropic API (the same model,
#   MODEL_SLUG sonnet55api: that run's files are in logs/) is refused before anything starts, in a dry run too. The API grid
#   (scripts/run_final_four_api_grid.sh) refuses the other way round, and the continuation either way.
#
# The line to (re-)invoke (the default steps, the original datasets, the 07:00 stop):
#   bash scripts/run_final_bigpilot_sonnet55_grid_run1.sh >> logs/final_bigpilot_sonnet55_grid_run1.chain.log 2>&1
#   DRY_RUN=1 bash scripts/run_final_bigpilot_sonnet55_grid_run1.sh      # every step's names and commands, nothing run
# On a machine with only the repository (on a Mac too: bash <file>), every step and no 07:00 stop:
#   NO_0700_STOP=1 TEXT_FROM=data/final_matched_benchmark/final_matched_benchmark.jsonl \
#     STEPS=wrapper_claimfix,rationale,critic,summary_graph,briefs bash scripts/run_final_bigpilot_sonnet55_grid_run1.sh >> ...chain.log 2>&1
#
#   STEPS       the steps wanted, space- or comma-separated, in any order: they always run in the order above (the critic
#               after the rationale it reviews). Default "rationale critic summary_graph briefs"
#   TEXT_FROM   the final benchmark's self-contained file (data/final_matched_benchmark/final_matched_benchmark.jsonl),
#               read instead of hydrating the original datasets: handed to every step. Needed on a machine
#               that has only the repository (no TRIVIA+ parquet, no CAP/markdown). The summary graph's
#               CLI runner (src/summary_graph_runners/run_summary_graph_claude_mirror.py) reads it too
#   NO_0700_STOP=1  no 07:00 stop (the rule below is then off). Unset: the stop
#   OPEN_GATES=1  open the four gates below in one command and run nothing, only while every gated prompt is
#               still the one the 2026-10-14 probes sent (python -m src.bigpilot_reuse --gate-prompts); otherwise no gate
#               is opened (exit 2). With DRY_RUN=1: checked and said, nothing written
#   SEED_STORE  the briefs step's seed (default results/briefs/briefs_final_pilot_sonnet55_run1.jsonl, the final
#               pilot's first briefs replicate; checked whole before the briefs step starts). SEED_STORE= (set, empty) generates every brief.
#
# Each step is one driver run (both halves, one fresh cache, the run check, one report), started from a snapshot of the
# driver copied into logs/ (bash reads a script as it runs it, so the drivers may be edited while an earlier step runs).
# Every step runs 5 workers (the drivers' Claude Code CLI default; WORKERS and GEN_WORKERS are cleared for them).
# A spent usage window is waited out inside the drivers. A step already reported is skipped, so re-invoking this line
# resumes the unfinished one from its own cache.
# A step whose prompt has not been probed on this queue waits for its gate, logs/final_bigpilot_sonnet55_grid_run1.gate_<step>,
#   created by hand only after a clean two-statement probe (one CAP answer with pictures + one ClimateCheck statement),
#   or after checking that the 2026-10-14 probes of the full-benchmark queue (logs/final_four_sonnet55_grid_run1.gate_<step>)
#   sent the prompt hash this step sends: OPEN_GATES=1 does that check and opens them. Polled every 5 minutes
#   for up to 24 hours; then the chain stops (exit 7).
# The critic step needs the rationale step reported; its first pass is the rationale run's newest predictions file per
#   half, and every statement the rationale run left without a verdict goes into SKIP_ITEMS (recorded with no call).
# The seat at the chain's start is held: a different seat stops the chain (exit 4: continuing on another seat is a
#   deliberate decision).
# No runs after 07:00 German time, unless NO_0700_STOP=1. The chain starts no step at or after the
#   first 07:00 after it started, and stops a step still running then (its process tree, claude calls included): exit 5.
#   Calls in flight are asked again on resume; re-invoke only when runs are allowed again.
#   (scripts/stop_final_four_queue_at.ps1 stops this queue too.)
# A step that stops on anything else does not stop the queue: the next step starts, and the stopped one resumes on the
# next invocation.
set -u
# bash 4.4 or newer: a Mac's built-in bash (3.2) stops on an empty flag list under set -u ("unbound variable")
if [ "${BASH_VERSINFO[0]}" -lt 4 ] || { [ "${BASH_VERSINFO[0]}" -eq 4 ] && [ "${BASH_VERSINFO[1]}" -lt 4 ]; }; then
  echo "This script needs bash 4.4 or newer; this is bash $BASH_VERSION (on a Mac: brew install bash, then open a new terminal). Not starting."
  exit 2
fi
# macOS's grep puts the words of GREP_OPTIONS in front of its own arguments (GNU grep ignores the variable), so a
# shell profile exporting --color=always or -n would garble every log line read back below: cleared for this script
# and everything it starts
unset GREP_OPTIONS
cd "$(dirname "$0")/.." 2>/dev/null || cd .
# the venv's interpreter: Windows layout first (this repo's), then POSIX, then whatever `python` is (a Mac may
# have only `python3` outside a venv)
if [ -z "${PY:-}" ]; then
  if [ -x .venv/Scripts/python.exe ]; then PY=.venv/Scripts/python.exe
  elif [ -x .venv/bin/python ]; then PY=.venv/bin/python
  elif command -v python >/dev/null 2>&1; then PY=python
  else PY=python3; fi
fi
export PY PYTHONIOENCODING=utf-8
DRY_RUN=${DRY_RUN:-}
RUN=1
MODEL=claude-sonnet-5-5-cc
SLUG=sonnet55
# the same model's runs on the Anthropic API carry this slug (the guides' MODEL_SLUG): one route per configuration
API_SLUG=sonnet55api
SEED_STORE=${SEED_STORE-results/briefs/briefs_final_pilot_sonnet55_run1.jsonl}
TEXT_FROM=${TEXT_FROM:-}
NO_0700_STOP=${NO_0700_STOP:-}
OPEN_GATES=${OPEN_GATES:-}
CHAIN=final_bigpilot_${SLUG}_grid_run${RUN}
ALL_STEPS="wrapper_claimfix rationale critic summary_graph briefs"
# the steps wanted: a subset in any order, space- or comma-separated; they run in the queue's own order
WANT=${STEPS:-rationale critic summary_graph briefs}
WANT=${WANT//,/ }
WANT=${WANT//wrapper_claim_fix/wrapper_claimfix}   # the full benchmark's queue's spelling
for s in $WANT; do
  case " $ALL_STEPS " in
    *" $s "*) ;;
    *) echo "unknown step '$s'. The steps are: $ALL_STEPS. Not starting."; exit 2 ;;
  esac
done
if [ -z "${WANT// /}" ]; then echo "STEPS names no step. The steps are: $ALL_STEPS. Not starting."; exit 2; fi
STEPS=$(for s in $ALL_STEPS; do case " $WANT " in *" $s "*) printf '%s ' "$s" ;; esac; done)
STEPS=${STEPS% }
wanted () { case " $STEPS " in *" $1 "*) return 0 ;; esac; return 1; }
case "$NO_0700_STOP" in
  ""|1) ;;
  *) echo "NO_0700_STOP takes 1 (no 07:00 stop) or nothing (the stop), not '$NO_0700_STOP'. Not starting."; exit 2 ;;
esac
case "$OPEN_GATES" in
  ""|1) ;;
  *) echo "OPEN_GATES takes 1 (open the gates, run nothing) or nothing, not '$OPEN_GATES'. Not starting."; exit 2 ;;
esac
GATE_POLL_S=${GATE_POLL_S:-300}
GATE_MAX_POLLS=${GATE_MAX_POLLS:-288}
# how often a running step is looked at (the 07:00 stop's resolution); the tests shorten it
STEP_POLL_S=${STEP_POLL_S:-15}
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
gate_of () { case "$1" in rationale|critic|summary_graph|briefs) echo "logs/$CHAIN.gate_$1" ;; esac; }

# The four gates in one command. The prompts they guard were sent by clean probes on 2026-10-14, so a gate is
#   opened with no new probe -- but only while every gated prompt is still the one sent then.
if [ -n "$OPEN_GATES" ]; then
  lines=$("$PY" -m src.bigpilot_reuse --gate-prompts); rc=$?
  printf '%s\n' "$lines"
  if [ "$rc" -ne 0 ]; then
    echo "no gate opened: a step's prompt is not the one its 2026-10-14 probe sent (above). Stop and ask."
    exit 2
  fi
  for step in rationale critic summary_graph briefs; do
    gate=$(gate_of "$step")
    if [ -f "$gate" ]; then echo "$step: its gate is already there ($gate)"; continue; fi
    if [ -n "$DRY_RUN" ]; then echo "$step: would open $gate (dry run: nothing written)"; continue; fi
    printf '%s opened with OPEN_GATES=1: %s\n' "$(stamp)" "$(printf '%s\n' "$lines" | grep "^$step: ")" > "$gate"
    echo "$step: gate opened ($gate)"
  done
  exit 0
fi

# every knob a driver reads is set explicitly per step: whatever the caller's shell exported is cleared first
ENV_CLEAR=(env -u COND -u LABEL -u EXTRA -u SUMMARY_GRAPH -u JUDGES -u ORIGINAL_PROMPT -u SKIP_ITEMS
           -u ITEM_IDS_FROM_scientific -u ITEM_IDS_FROM_general -u DETECTOR -u GEN_SUB -u PILOT -u BIGPILOT -u DRY_RUN
           -u CAP_USD -u TEXT_FROM -u WORKERS -u GEN_WORKERS -u SEAT_EXPECTED)
step_env () {    # $1 = step: the driver it runs (STEP_DRIVER) and its KEY=VALUE settings (STEP_ENV)
  STEP_DRIVER=scripts/run_final_benchmark.sh
  STEP_ENV=(RUN="$RUN" MODEL="$MODEL" MODEL_SLUG="$SLUG" BIGPILOT=1)
  case "$1" in
    wrapper_claimfix)  STEP_DRIVER=scripts/run_final_bigpilot_continue_claimfix.sh; STEP_ENV=(MODEL="$MODEL") ;;
    rationale)         STEP_ENV+=(SUB=effort_xhigh COND=ARN LABEL=effort_xhigh_rationale) ;;
    critic)            STEP_ENV+=(SUB=effort_xhigh COND=ACN LABEL=effort_xhigh_critic) ;;
    summary_graph)     STEP_ENV+=(SUB=effort_high GEN_SUB=effort_medium SUMMARY_GRAPH=1 JUDGES=SGD) ;;
    briefs)            STEP_DRIVER=scripts/run_final_bigpilot_briefs.sh; STEP_ENV=(RUN="$RUN" SEED_STORE="$SEED_STORE") ;;
  esac
  # every step, the summary graph included (its CLI runner's --text-from)
  if [ -n "$TEXT_FROM" ]; then STEP_ENV+=(TEXT_FROM="$TEXT_FROM"); fi
}
dry_of () {      # $1 = step: its driver's own dry run (the critic's with placeholders until its first pass exists)
  step_env "$1"
  if [ "$1" = critic ]; then
    STEP_ENV+=("ITEM_IDS_FROM_scientific=<the rationale run's newest scientific predictions>"
               "ITEM_IDS_FROM_general=<the rationale run's newest general predictions>")
  fi
  "${ENV_CLEAR[@]}" "${STEP_ENV[@]}" DRY_RUN=1 bash "$STEP_DRIVER"
}
# every step's tag comes from its driver's own dry run, never from a copy of its naming rule here
tag_of () { local out; out=$(dry_of "$1") || return 1; printf '%s\n' "$out" | head -1 | awk '{print $2}'; }
alive () { [ -f "$1" ] && ps -p "$(cat "$1")" >/dev/null 2>&1; }
snapshot () {    # $1 = driver, $2 = tag: a private copy in logs/ (its cd "$(dirname "$0")/.." lands on the repo root)
  local snap="logs/$2.$(basename "$1" .sh)_snapshot.sh"
  cp "$1" "$snap" && echo "$snap"
}
newest_predictions () {   # $1 = tag, $2 = half: the predictions file of that half's newest leg (either separator)
  local log
  log=$(ls -t logs/"$1".$2.leg_*.log 2>/dev/null | head -1)
  [ -n "$log" ] && grep -h "^predictions      :" "$log" | tail -1 | sed 's/^predictions      : //' | tr -d '\r' | tr '\\' '/'
}

SEED_PROBLEM=
for step in $STEPS; do
  out=$(dry_of "$step"); rc=$?
  if [ "$rc" -ne 0 ] && [ "$step" = briefs ] && [ -n "$SEED_STORE" ]; then
    # the seed store is absent or does not match the run's settings: only the briefs step waits (run_step returns 8),
    # and its tag comes from its driver's dry run without the seed; every other step still runs
    SEED_PROBLEM=$(printf '%s\n' "$out" | grep -v '^$' | tail -2 | tr '\n' ' ')
    out=$(SEED_STORE= dry_of "$step"); rc=$?
  fi
  if [ "$rc" -ne 0 ]; then echo "$out"; echo "the $step step's driver refused its own dry run (above). Not starting."; exit 2; fi
  if [ "$step" = briefs ]; then   # its judge reports it: the judge driver's tag, from the briefs driver's dry run
    tag=$(printf '%s\n' "$out" | awk '/the judge driver.s own dry run:/{f=1; next} f && $1 == "tag" {print $2; exit}')
  else
    tag=$(printf '%s\n' "$out" | head -1 | awk '{print $2}')
  fi
  [ -n "$tag" ] || { echo "could not read the $step step's tag from its driver. Not starting."; exit 2; }
  printf -v "TAG_$step" '%s' "$tag"
  printf -v "DRY_$step" '%s' "$out"
done
# (empty for a step outside STEPS: the critic alone still asks for the rationale step's tag, critic_inputs)
tag_for () { local v=TAG_$1; echo "${!v:-}"; }

# One route per configuration. A step whose configuration was started on the Anthropic API is refused:
#   its answers are that route's, and asking them again here would leave two runs of one configuration. Started = the
#   API run's driver began it: its `.started` marker or a leg log (`<tag>.<half>.leg_*.log`) under this step's tag with
#   this queue's slug swapped for the API's (the briefs: its generation's tag too). A snapshot or a driver log the API
#   grid writes before its driver decided anything does not count (a step refused before any call blocks nothing).
#   Checked when the line starts (in a dry run too) and again right before each step starts (route_conflict).
route_started () { [ -f "logs/$1.started" ] || compgen -G "logs/$1.*.leg_*.log" > /dev/null; }
route_conflict () {   # $1 = step: one line naming the API run of the same configuration, or nothing
  local tag other
  tag=$(tag_for "$1")
  for other in "${tag/_${SLUG}_/_${API_SLUG}_}" $([ "$1" = briefs ] && echo "final_bigpilot_${API_SLUG}_briefgen_run${RUN}"); do
    if route_started "$other"; then
      echo "$1: this configuration was started on the Anthropic API (logs/$other.*)"; return 0
    fi
  done
  return 1
}
CONFLICTS=()
for step in $STEPS; do
  if line=$(route_conflict "$step"); then CONFLICTS+=("$line"); fi
done
if [ "${#CONFLICTS[@]}" -gt 0 ]; then
  printf '⛔ %s\n' "${CONFLICTS[@]}"
  echo "One route per configuration: finish each of these on the Anthropic API and leave it out of STEPS. Not starting."
  exit 2
fi

if [ -n "$DRY_RUN" ]; then
  if [ -n "$NO_0700_STOP" ]; then
    stop_note="off (NO_0700_STOP=1)"
  else
    stop_note="on: no step starts at or after 07:00 local time and one still running then is stopped (NO_0700_STOP=1 turns it off)"
  fi
  echo "chain $CHAIN · $MODEL on the Claude Code CLI · steps: $STEPS · seed store: ${SEED_STORE:-none (every brief generated)}"
  echo "   texts: ${TEXT_FROM:-the original datasets, hydrated (TEXT_FROM unset)} · 07:00 stop: $stop_note"
  for cfg in plain wrapper; do echo "   ⭐ $cfg: $("$PY" -m src.bigpilot_reuse --covers "$MODEL" "$cfg" | sed 's/ Running this step.*//')"; done
  echo "   ⭐ plain Opus 5.5: $("$PY" -m src.bigpilot_reuse --covers claude-opus-5-5-cc plain | sed 's/ Running this step.*//')"
  if ! wanted wrapper_claimfix; then
    # (the count is the committed pin's: the big-pilot statements the paused CLI run left)
    pinned=$(grep -c . results/subsets/claimfix_bigpilot_continuation_ids_general.jsonl 2>/dev/null) || pinned="?"
    echo "   ⭐ + Wrapper (claim fix): not in these steps: its $pinned unanswered big-pilot statements are asked on ONE" \
         "route, the Anthropic API (MODEL=claude-sonnet-5-5-api CAP_USD=<cap> bash" \
         "scripts/run_final_bigpilot_continue_claimfix.sh) or this queue (STEPS with wrapper_claimfix)"
  fi
  for step in $STEPS; do
    tag=$(tag_for "$step")
    if [ -f "logs/$tag.reported" ]; then state="already reported ($(cat "logs/$tag.reported"))"; else state="not reported yet"; fi
    gate=$(gate_of "$step")
    if [ -n "$gate" ]; then
      if [ -f "$gate" ]; then state="$state · gate there"; else state="$state · waits for its gate $gate"; fi
    fi
    echo "== $step · $tag · $state"
    reuse=$("$PY" -m src.bigpilot_reuse --covers "$MODEL" "$step")
    if [ -n "$reuse" ]; then echo "   ⭐ $reuse"; fi
    if [ "$step" = briefs ] && [ -n "$SEED_PROBLEM" ]; then
      echo "   ⛔ the seed store $SEED_STORE cannot seed this run ($SEED_PROBLEM): the briefs step will not start until it" \
           "is fixed, or SEED_STORE= (generate every brief) is set. Stop and ask."
    fi
    v=DRY_$step; printf '%s\n' "${!v}" | sed 's/^/    /'
  done
  exit 0
fi

# ---- the real run -------------------------------------------------------------------------------------------------
# (a pid file left by a crash or a power cut can name a process that is not ours by now: the refusal says what to do)
stale_hint () { echo "if no run is going (after a crash or a restart, say), delete $1 and run the same line again"; }
if alive "logs/$CHAIN.pid"; then
  say "this chain is already running (pid $(cat "logs/$CHAIN.pid")): not starting a second copy; $(stale_hint "logs/$CHAIN.pid")"
  exit 5
fi
for step in $STEPS; do
  if alive "logs/$(tag_for "$step").pid"; then
    say "$(tag_for "$step")'s driver is already running (pid $(cat "logs/$(tag_for "$step").pid")): not starting a second copy;"         "$(stale_hint "logs/$(tag_for "$step").pid")"
    exit 5
  fi
done
BRIEFGEN_PID=logs/final_bigpilot_${SLUG}_briefgen_run${RUN}.pid
if alive "$BRIEFGEN_PID"; then
  say "the briefs driver is already running (pid $(cat "$BRIEFGEN_PID")): not starting a second copy; $(stale_hint "$BRIEFGEN_PID")"
  exit 5
fi
echo $$ > "logs/$CHAIN.pid"
trap 'rm -f "logs/$CHAIN.pid"' EXIT
# On a Mac: keep it awake between the steps too (each step's driver keeps it awake while it runs), and let the run hold
# more open files than macOS's default 256. Neither does anything where caffeinate is missing or the limit is higher.
if command -v caffeinate >/dev/null 2>&1; then caffeinate -is -w $$ >/dev/null 2>&1 & fi
nofile=$(ulimit -S -n 2>/dev/null)
if [ "$nofile" != unlimited ] && [ "$nofile" -lt 4096 ] 2>/dev/null; then ulimit -S -n 4096 2>/dev/null; fi
SEAT0=$(seat_read)
if [ -z "$SEAT0" ]; then say "could not read the Claude seat; not starting"; exit 4; fi
if [ -n "$NO_0700_STOP" ]; then
  DEADLINE=
  say "chain: Sonnet 5.5 on the big pilot, run $RUN, steps $STEPS, on seat $SEAT0, no 07:00 stop (NO_0700_STOP=1)"
else
  # the first 07:00 local (German) time after the chain starts, as epoch seconds: no step runs at or after it
  DEADLINE=$("$PY" -c "import datetime as d
n = d.datetime.now(); t = n.replace(hour=7, minute=0, second=0, microsecond=0)
print(int((t if t > n else t + d.timedelta(days=1)).timestamp()))")
  if [ -z "$DEADLINE" ]; then say "could not compute the 07:00 deadline; not starting"; exit 1; fi
  say "chain: Sonnet 5.5 on the big pilot, run $RUN, steps $STEPS, on seat $SEAT0, stops by $("$PY" -c "import datetime as d; print(d.datetime.fromtimestamp($DEADLINE).strftime('%Y-%m-%d %H:%M'))") German (no runs after 07:00)"
fi
past_deadline () { [ -n "$DEADLINE" ] && [ "$(date +%s)" -ge "$DEADLINE" ]; }
kill_tree () {   # $1 = pid: that process and every process under it (macOS, Linux; Git Bash uses taskkill instead)
  local child
  # frozen first, so it cannot start a new child (a new claude call) while its children are listed and stopped
  kill -STOP "$1" 2>/dev/null
  for child in $(pgrep -P "$1" 2>/dev/null); do kill_tree "$child"; done
  kill -TERM "$1" 2>/dev/null
  kill -CONT "$1" 2>/dev/null     # a frozen process acts on its TERM once it runs again
}
# The step runs in the background (so the 07:00 clock can watch it), and a background command of a script
#   ignores Ctrl+C. So Ctrl+C, a closed terminal or a kill reaches the queue alone, and the queue stops the running step
#   with every process under it (its claude calls included), as the 07:00 stop does. Finished answers are kept; calls in
#   flight are asked again on resume.
STEP_PID=
stop_step () {
  local pid=${STEP_PID:-} wp
  [ -n "$pid" ] || return 0
  wp=$(cat "/proc/$pid/winpid" 2>/dev/null)
  if [ -n "$wp" ] && command -v taskkill >/dev/null 2>&1; then taskkill //PID "$wp" //T //F > /dev/null 2>&1; else kill_tree "$pid"; fi
  wait "$pid" 2>/dev/null
  STEP_PID=
}
# (the handler first ignores further signals, so a second Ctrl+C during the cleanup cannot cut it short)
trap 'trap "" INT TERM HUP; say "interrupted: stopping the running step and its calls (finished answers are kept; run the same line again to resume)"; stop_step; exit 130' INT TERM HUP

critic_inputs () {   # the critic's first pass and the statements it must be told to skip, in CRITIC_ENV; 8 = not available
  local rtag ps pg skips
  CRITIC_ENV=()
  rtag=$(tag_for rationale)
  if [ -z "$rtag" ]; then
    rtag=$(tag_of rationale) || { say "critic: could not read the rationale step's tag; not started"; return 8; }
  fi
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
  say "critic: first pass $ps + $pg; statements with no first-pass verdict, recorded with no call: $(echo $skips | wc -w | tr -d ' ') (${skips:-none})"
  CRITIC_ENV=("ITEM_IDS_FROM_scientific=$ps" "ITEM_IDS_FROM_general=$pg" "SKIP_ITEMS=$skips")
}

run_step () {    # $1 = step: runs it, returns the driver's exit code (5 = stopped at 07:00, 8 = a dependency missing, 9 = no snapshot)
  local step=$1 tag snap log pid wp
  tag=$(tag_for "$step")
  step_env "$step"
  case "$step" in
    critic)
      critic_inputs || return $?
      STEP_ENV+=("${CRITIC_ENV[@]}") ;;
    briefs)
      if [ -n "$SEED_PROBLEM" ]; then
        say "briefs: the seed store $SEED_STORE cannot seed this run ($SEED_PROBLEM); not started. Stop and ask: fix it," \
            "or set SEED_STORE= to generate every brief."
        return 8
      fi
      STEP_ENV+=(SEAT_EXPECTED="$SEAT0")
      tag=final_bigpilot_${SLUG}_briefgen_run${RUN} ;;
  esac
  snap=$(snapshot "$STEP_DRIVER" "$tag") || return 9
  log=logs/$tag.driver.log
  "${ENV_CLEAR[@]}" "${STEP_ENV[@]}" bash "$snap" >> "$log" 2>&1 &
  pid=$!
  STEP_PID=$pid
  while kill -0 "$pid" 2>/dev/null; do
    if past_deadline; then
      say "$step: 07:00 German reached mid-step; stopping it (process $pid and its calls). Calls in flight are asked again on resume."
      stop_step
      return 5
    fi
    sleep "$STEP_POLL_S"
  done
  wait "$pid"
  local rc=$?
  STEP_PID=
  return "$rc"
}

last=0
for step in $STEPS; do
  tag=$(tag_for "$step")
  if [ -f "logs/$tag.reported" ]; then say "$step: already reported ($(cat "logs/$tag.reported")), skipping"; continue; fi
  gate=$(gate_of "$step")
  if [ -n "$gate" ] && [ ! -f "$gate" ]; then
    say "$step: waiting for its gate $gate (created once its probe came back clean, or by OPEN_GATES=1)"
    polls=0
    while [ ! -f "$gate" ]; do
      polls=$((polls+1))
      if [ "$polls" -gt "$GATE_MAX_POLLS" ]; then
        say "$step: no gate after $((GATE_MAX_POLLS * GATE_POLL_S / 3600)) h; the chain stops here. Re-invoke this line once the gate is there."
        exit 7
      fi
      if past_deadline; then say "$step: 07:00 German reached while waiting for its gate; the chain stops (no runs after 07:00)."; exit 5; fi
      sleep "$GATE_POLL_S"
    done
    say "$step: gate found ($(head -1 "$gate" 2>/dev/null))"
  fi
  if past_deadline; then say "$step: 07:00 German reached; not starting it (no runs after 07:00). Re-invoke this line when runs are allowed again."; exit 5; fi
  # checked again now, since the API run of this configuration may have begun while earlier steps ran
  if line=$(route_conflict "$step"); then
    say "⛔ $line: NOT started here (one route per configuration: finish it on the Anthropic API). Moving on."
    last=2
    continue
  fi
  now=$(seat_read)
  if [ "$now" != "$SEAT0" ]; then
    say "the seat is now '$now', not '$SEAT0': $step NOT started. Re-invoke when the seat is right."
    exit 4
  fi
  # (the briefs step's own driver log and progress file are its generation's; its judge reports the step)
  if [ "$step" = briefs ]; then log_tag=final_bigpilot_${SLUG}_briefgen_run${RUN}; else log_tag=$tag; fi
  say "$step: starting -> logs/$log_tag.driver.log (progress: logs/$log_tag.progress)"
  run_step "$step"
  rc=$?
  if [ "$rc" -eq 0 ]; then say "$step DONE and reported"; continue; fi
  if [ "$rc" -eq 4 ] || [ "$rc" -eq 5 ] || [ "$rc" -eq 130 ]; then
    say "$step stopped, exit $rc (4 = the seat changed, 5 = stopped at 07:00 or its run check failed: see" \
        "logs/$log_tag.progress, 130 = interrupted): the chain stops. Re-invoke this line to resume."
    exit "$rc"
  fi
  say "$step stopped, exit $rc (see logs/$log_tag.progress): moving on. Re-invoke this line to resume it."
  last=$rc
done
say "chain finished (last non-zero step exit: $last)"
exit "$last"
