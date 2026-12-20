# The seven configurations of the final grid for one model on a direct API route (an API key; never OpenRouter and never
# the Claude Code CLI), run 1 each by default, on the final matched benchmark (or its pilot, PILOT=1, or the big pilot,
# BIGPILOT=1). The Claude subscription's grids are scripts/run_final_four_sonnet55_grid_run1.sh and, on the big pilot,
# scripts/run_final_bigpilot_sonnet55_grid_run1.sh (seat guard, usage-window waits, gates); this one has
# none of those: a 429 is waited out inside the client, every paid process carries a dollar cap, and nothing waits for a gate.
#
#   step              configuration                  how
#   plain             the plain detector             AN (lenient + list prompt), effort_high
#   wrapper           + Wrapper                      RC: triplet extraction, joint(5) checks, effort_high
#   wrapper_claimfix  + Wrapper (claim fix)          the same + --claim-context
#   rationale         + Rationale                    ARN, effort_xhigh
#   critic            + Rationale + Critic           ACN, effort_xhigh, over the rationale step's answers
#   summary_graph     + Summary Graph + Document     graph effort_medium, judge effort_high, JUDGES=SGD
#   briefs            + Briefs (xhigh)               scripts/run_final_four_api_briefs.sh: evidence briefs effort_xhigh,
#                                                    claim notes effort_high, then the BRN judge effort_xhigh
#
# Configure with environment variables:
#   MODEL       claude-sonnet-5-5-api, claude-opus-5-5-api or gpt-6-luna; anything else is refused        (required)
#   MODEL_SLUG  the model in every name: sonnet55api, opus55api, luna. Never a Claude subscription run's slug    (required)
#   RUN         1, 2, 3 ...                                                                              (required)
#   CAP_USD     the dollar cap of each configuration run (not of the whole grid): a positive number. A stop line, not
#               an exact budget: requests already in flight when it is reached finish and bill          (required)
#   STEPS       a subset, in any order, space- or comma-separated (default all seven). They always run in the order above
#   PILOT=1     the final-benchmark pilot (300 + 300 statements) instead of the full benchmark. GPT-6 Luna's pilot
#               run 1 is refused before any step is asked (it is its big-pilot run cut to the pilot); its other runs
#               are not
#   BIGPILOT=1  the big pilot (479 + 491 statements; the statement set the paper reports) instead; refused with
#               PILOT=1. Run 1's dry run says which steps reuse already covers (src.bigpilot_reuse: plain Sonnet 5.5, plain
#               Opus 5.5 and + Wrapper are their full CLI runs cut to the big pilot); the grid never skips such a step by
#               itself, so leave it out of STEPS. On Sonnet 5.5, run 1's wrapper_claimfix step is the continuation of the
#               paused CLI run (scripts/run_final_bigpilot_continue_claimfix.sh: only the statements it left)
#   SEED_STORE  the big pilot only (BIGPILOT=1): handed to the briefs step alone (scripts/run_final_four_api_briefs.sh
#               checks it whole before anything starts). A store the same model wrote through the Claude Code
#               CLI (a final-pilot store, committed) seeds an API run too; the run then mixes two routes at the brief
#               stage, and its T9 says so. Unset: every brief is generated
#   WORKERS     calls in flight per run (default 50, the API routes' cap); inherited by every step
#   TEXT_FROM   the final benchmark's self-contained file, read instead of hydrating the original datasets;
#               inherited by every step (see scripts/run_final_benchmark.sh and run_final_four_api_briefs.sh for what each
#               takes of it)
#   DRY_RUN=1   print every step's names and commands (the drivers' own dry runs), run nothing
#
# Usage (Git Bash, from the repo root):
#   RUN=1 MODEL=claude-sonnet-5-5-api MODEL_SLUG=sonnet55api CAP_USD=60 \
#     bash scripts/run_final_four_api_grid.sh >> logs/final_four_sonnet55api_apigrid_run1.chain.log 2>&1
#   ... STEPS="plain rationale" ...      only those two        ·        ... PILOT=1 ...      the pilot
#
# Each step is one scripts/run_final_benchmark.sh run (both halves, one fresh cache, --check-run, one report); the briefs
# step goes through its own driver, which calls that one for the judge. A step already reported is skipped, so
# re-invoking the same line resumes the unfinished one from its own cache and re-pays for nothing.
# Each step runs a snapshot of its driver copied into logs/ when the step starts: bash reads a script as it runs it,
#   so editing a driver while a step runs could make it execute the wrong lines.
# The grid stops at the first step that stops (any non-zero exit): on a paid API a second step starting after an error
#   would spend on the same fault. Exit 3 = that step's cap is spent (a clean stop: raise CAP_USD and re-invoke). Re-invoke
#   the same line to resume; STEPS skips a step you do not want.
# The critic step needs the rationale step reported. Its first pass is the rationale run's newest predictions file per
#   half (read off its newest leg log, as the driver's report does), and every statement the rationale run left without a
#   verdict (a refusal, a time-limit skip) goes into SKIP_ITEMS: the critic refuses a first-pass gap it was not told about,
#   and such a statement is recorded with no call.
# The names of every step come from the final driver itself (its own dry run), never from a copy of its naming rule here:
#   a rule that drifted would hide a reported step and run it, and pay for it, again.
# One route per configuration: on the big pilot, a step whose configuration this model already started on the
#   Claude Code CLI (its files in logs/ under the step's tag with "api" taken off the slug: sonnet55api -> sonnet55) is
#   refused before anything starts, in a dry run too. The CLI queue refuses the other way round.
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
: "${RUN:?set RUN}" "${MODEL:?set MODEL}" "${MODEL_SLUG:?set MODEL_SLUG (sonnet55api, opus55api or luna)}"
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
PILOT=${PILOT:-}
BIGPILOT=${BIGPILOT:-}
SEED_STORE=${SEED_STORE:-}
CAP_USD=${CAP_USD:-}
SLUG=$MODEL_SLUG
ALL_STEPS="plain wrapper wrapper_claimfix rationale critic summary_graph briefs"
if [ -n "$PILOT" ] && [ -n "$BIGPILOT" ]; then
  echo "PILOT=1 and BIGPILOT=1 name two statement sets (the final-benchmark pilot and the big pilot): set one. Not starting."
  exit 2
fi
if [ -n "$SEED_STORE" ] && [ -z "$BIGPILOT" ]; then
  echo "SEED_STORE seeds a run on the big pilot only (BIGPILOT=1). Not starting."; exit 2
fi
# A model may be kept to the big pilot (GPT-6 Luna, and Sonnet 5.5 / Opus 5.5 on the
#   API: src/final_benchmark.refused_run says which and why). Refused here, in a DRY_RUN too, before any step is asked
#   anything.
if [ -n "$PILOT" ]; then STATEMENT_SET=pilot; elif [ -n "$BIGPILOT" ]; then STATEMENT_SET=bigpilot; else STATEMENT_SET=final; fi
REFUSAL=$("$PY" -c "from src.final_benchmark import refused_run; print(refused_run('$MODEL', '$STATEMENT_SET', '$RUN') or '')") \
  || { echo "could not read src/final_benchmark.refused_run; not starting"; exit 2; }
if [ -n "$REFUSAL" ]; then echo "$REFUSAL Not starting."; exit 2; fi

case "$MODEL" in
  claude-*-api) ROUTE=anthropic ;;
  gpt-*)        ROUTE=openai ;;
  *) echo "$MODEL is not a direct API model (claude-*-api or gpt-*). The Claude subscription's grid is" \
          "scripts/run_final_four_sonnet55_grid_run1.sh. Not starting."; exit 2 ;;
esac
REGISTERED=$("$PY" -c "from src.models import MODELS; s = MODELS.get('$MODEL'); print(s.provider_api if s else '')")
if [ "$REGISTERED" != "$ROUTE" ]; then
  echo "$MODEL is not registered on the $ROUTE API route in src/models.py (it says '${REGISTERED:-not registered}'); not starting"
  exit 2
fi
# a paid run never starts without a cap -- refused in a DRY_RUN too
if [ -z "$CAP_USD" ]; then
  echo "$MODEL is PAID (an API key bills every call): set CAP_USD to the dollar cap of EACH configuration run. Not starting."; exit 2
fi
if ! [[ "$CAP_USD" =~ ^([0-9]+\.?[0-9]*|\.[0-9]+)$ ]] || ! awk -v c="$CAP_USD" 'BEGIN{exit !(c + 0 > 0)}'; then
  echo "CAP_USD='$CAP_USD' is not a positive dollar amount (a plain number such as 60 or 12.50). Not starting."; exit 2
fi
# the steps wanted: a subset in any order, space- or comma-separated; they run in the grid's own order
WANT=${STEPS:-$ALL_STEPS}
WANT=${WANT//,/ }
WANT=${WANT//wrapper_claim_fix/wrapper_claimfix}   # the Claude subscription grid's spelling
for s in $WANT; do
  case " $ALL_STEPS " in
    *" $s "*) ;;
    *) echo "unknown step '$s'. The steps are: $ALL_STEPS. Not starting."; exit 2 ;;
  esac
done
if [ -z "${WANT// /}" ]; then echo "STEPS names no step. The steps are: $ALL_STEPS. Not starting."; exit 2; fi
wanted () { case " $WANT " in *" $1 "*) return 0 ;; esac; return 1; }

if [ -n "$PILOT" ]; then BENCH=final_pilot; elif [ -n "$BIGPILOT" ]; then BENCH=final_bigpilot; else BENCH=final_four; fi
CHAIN=${BENCH}_${SLUG}_apigrid_run${RUN}
BRIEF_STORE=results/briefs/briefs_${BENCH}_${SLUG}_run${RUN}.jsonl
BRIEFGEN_TAG=${BENCH}_${SLUG}_briefgen_run${RUN}

# every knob the final driver reads is set explicitly per step: whatever the caller's shell exported is cleared first
ENV_CLEAR=(env -u COND -u LABEL -u EXTRA -u SUMMARY_GRAPH -u JUDGES -u ORIGINAL_PROMPT -u SKIP_ITEMS
           -u ITEM_IDS_FROM_scientific -u ITEM_IDS_FROM_general -u DETECTOR -u GEN_SUB -u PILOT -u BIGPILOT -u DRY_RUN
           -u SEED_STORE)

# On the big pilot, run 1 of Sonnet 5.5's claim-fix step continues the paused CLI run (its answers are kept;
#   only the statements it left are asked), through its own driver
continuation () { [ "$1" = wrapper_claimfix ] && [ -n "$BIGPILOT" ] && [ "$RUN" = 1 ] && [ "$MODEL" = claude-sonnet-5-5-api ]; }

step_env () {   # $1 = step: the KEY=VALUE settings of that step's run, in STEP_ENV
  STEP_ENV=(RUN="$RUN" MODEL="$MODEL" MODEL_SLUG="$SLUG" CAP_USD="$CAP_USD")
  if [ -n "$PILOT" ]; then STEP_ENV+=(PILOT=1); fi
  if [ -n "$BIGPILOT" ]; then STEP_ENV+=(BIGPILOT=1); fi
  case "$1" in
    plain)            STEP_ENV+=(SUB=effort_high) ;;
    wrapper)          STEP_ENV+=(SUB=effort_high COND=RC LABEL=refchecker_joint5_effort_high
                                 "EXTRA=--pilot --detector refchecker --claim-format triplet --joint") ;;
    wrapper_claimfix) STEP_ENV+=(SUB=effort_high COND=RC LABEL=refchecker_joint5ctx_effort_high
                                 "EXTRA=--pilot --detector refchecker --claim-format triplet --joint --claim-context") ;;
    rationale)        STEP_ENV+=(SUB=effort_xhigh COND=ARN LABEL=effort_xhigh_rationale) ;;
    critic)           STEP_ENV+=(SUB=effort_xhigh COND=ACN LABEL=effort_xhigh_critic) ;;
    summary_graph)    STEP_ENV+=(SUB=effort_high GEN_SUB=effort_medium SUMMARY_GRAPH=1 JUDGES=SGD) ;;
    briefs)           STEP_ENV+=(SUB=effort_xhigh COND=BRN LABEL=effort_xhigh_briefs
                                 "EXTRA=--pilot --briefs $BRIEF_STORE")
                      if [ -n "$SEED_STORE" ]; then STEP_ENV+=(SEED_STORE="$SEED_STORE"); fi ;;
  esac
}
final_dry () {   # $1 = step: the final driver's own dry run for it (for the briefs step: its BRN judge's)
  step_env "$1"
  if continuation "$1"; then      # the continuation driver's own dry run (its first line names its tag too)
    "${ENV_CLEAR[@]}" "${STEP_ENV[@]}" DRY_RUN=1 bash scripts/run_final_bigpilot_continue_claimfix.sh
    return $?
  fi
  "${ENV_CLEAR[@]}" "${STEP_ENV[@]}" DRY_RUN=1 bash scripts/run_final_benchmark.sh
}
tag_of () {      # $1 = step: the TAG the final driver gives it, asked of the driver itself
  local out
  out=$(final_dry "$1") || { echo "$out"; return 1; }
  printf '%s\n' "$out" | head -1 | awk '{print $2}'
}
indent () { sed 's/^/    /'; }

# every step's tag, up front (a refusal of the driver -- a clash of names, say -- shows here, before anything starts);
# its dry run is kept, and a DRY_RUN of the grid prints it
for step in $ALL_STEPS; do
  wanted "$step" || continue
  out=$(final_dry "$step") || { echo "$out"; echo "the final driver refused the $step step (above). Not starting."; exit 2; }
  tag=$(printf '%s\n' "$out" | head -1 | awk '{print $2}')
  if [ -z "$tag" ]; then echo "could not read the $step step's tag from the final driver. Not starting."; exit 2; fi
  printf -v "TAG_$step" '%s' "$tag"
  printf -v "DRY_$step" '%s' "$out"
done
# a step outside STEPS (the critic still needs the rationale run's tag) is asked of the driver when it is wanted
tag_for () { local v=TAG_$1; if [ -n "${!v:-}" ]; then echo "${!v}"; else tag_of "$1"; fi; }

# One route per configuration. On the big pilot, a step whose configuration the same model already started
#   on the Claude Code CLI is refused: started = that run's driver began it, its `.started` marker or a leg log
#   (`<tag>.<half>.leg_*.log`) under this step's tag with the slug's "api" taken off (sonnet55api -> sonnet55, the CLI
#   queue's: scripts/run_final_bigpilot_sonnet55_grid_run1.sh; the briefs: its generation's tag too). A snapshot or a
#   driver log written before its driver decided anything does not count. Checked when the line starts (in a dry run
#   too) and again right before each step starts (route_conflict).
CLI_SLUG=
if [ -n "$BIGPILOT" ] && [ "$SLUG" != "${SLUG%api}" ]; then CLI_SLUG=${SLUG%api}; fi
route_started () { [ -f "logs/$1.started" ] || compgen -G "logs/$1.*.leg_*.log" > /dev/null; }
route_conflict () {   # $1 = step: one line naming the CLI run of the same configuration, or nothing
  local tag other
  [ -n "$CLI_SLUG" ] || return 1
  tag=$(tag_for "$1")
  for other in "${tag/_${SLUG}_/_${CLI_SLUG}_}" $([ "$1" = briefs ] && echo "${BRIEFGEN_TAG/_${SLUG}_/_${CLI_SLUG}_}"); do
    if route_started "$other"; then
      echo "$1: this configuration was started on the Claude Code CLI (logs/$other.*)"; return 0
    fi
  done
  return 1
}
CONFLICTS=()
for step in $ALL_STEPS; do
  wanted "$step" || continue
  if line=$(route_conflict "$step"); then CONFLICTS+=("$line"); fi
done
if [ "${#CONFLICTS[@]}" -gt 0 ]; then
  printf '⛔ %s\n' "${CONFLICTS[@]}"
  echo "One route per configuration: finish each of these on the Claude Code CLI and leave it out of STEPS. Not starting."
  exit 2
fi

newest_predictions () {   # $1 = tag, $2 = half: the predictions file of that half's newest leg
  local log p posix
  log=$(ls -t logs/"$1".$2.leg_*.log 2>/dev/null | head -1)
  [ -n "$log" ] || return 1
  p=$(grep -h "^predictions      :" "$log" | tail -1 | sed 's/^predictions      : //' | tr -d '\r')
  # a leg log written on Windows names it with backslashes, which macOS and Linux read as part of the name
  if [ -n "$p" ] && [ ! -f "$p" ]; then
    posix=$(printf '%s' "$p" | tr '\\' '/')
    if [ -f "$posix" ]; then p=$posix; fi
  fi
  printf '%s\n' "$p"
}
critic_inputs () {   # the critic's first pass and the statements it must be told to skip, in CRITIC_ENV; 8 = not available
  local rtag pred_sci pred_gen skips
  CRITIC_ENV=()
  rtag=$(tag_for rationale 2>/dev/null)
  if [ -z "$rtag" ] || [ ! -f "logs/$rtag.reported" ]; then
    if [ -n "$DRY_RUN" ]; then
      CRITIC_ENV=("ITEM_IDS_FROM_scientific=<the rationale run's newest scientific predictions>"
                  "ITEM_IDS_FROM_general=<the rationale run's newest general predictions>")
      return 0
    fi
    say "critic: the rationale run (${rtag:-not in STEPS}) is not reported yet; not started"; return 8
  fi
  pred_sci=$(newest_predictions "$rtag" scientific); pred_gen=$(newest_predictions "$rtag" general)
  if [ -z "$pred_sci" ] || [ -z "$pred_gen" ] || [ ! -f "$pred_sci" ] || [ ! -f "$pred_gen" ]; then
    say "critic: could not find the rationale run's predictions ('$pred_sci', '$pred_gen'); not started"; return 8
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
print(' '.join(bad))" "$pred_sci" "$pred_gen") || { say "critic: could not read the rationale run's predictions; not started"; return 8; }
  say "critic: first pass $pred_sci + $pred_gen; statements with no first-pass verdict, recorded with no call: $(echo $skips | wc -w | tr -d ' ') (${skips:-none})"
  CRITIC_ENV=("ITEM_IDS_FROM_scientific=$pred_sci" "ITEM_IDS_FROM_general=$pred_gen" "SKIP_ITEMS=$skips")
}
stamp () { date -u +%Y-%m-%dT%H:%M:%SZ; }
say () { echo "[$(stamp)] $*"; }

if [ -n "$DRY_RUN" ]; then
  echo "grid $CHAIN · $MODEL ($ROUTE API) · cap \$$CAP_USD per configuration run · steps: $(for s in $ALL_STEPS; do wanted "$s" && printf '%s ' "$s"; done)"
  for step in $ALL_STEPS; do
    wanted "$step" || continue
    tag=$(tag_for "$step")
    if [ -f "logs/$tag.reported" ]; then state="already reported ($(cat "logs/$tag.reported"))"; else state="not reported yet"; fi
    echo "== $step · $tag · $state"
    # what reuse already covers of this step on the big pilot (run 1 only); said, never acted on
    if [ -n "$BIGPILOT" ] && [ "$RUN" = 1 ]; then
      reuse=$("$PY" -m src.bigpilot_reuse --covers "$MODEL" "$step") || { echo "could not read src.bigpilot_reuse"; exit 2; }
      if [ -n "$reuse" ]; then echo "   ⭐ $reuse"; fi
    fi
    case "$step" in
      critic)   # its first-pass files are known only once the rationale run is reported: ask the driver again with them
        critic_inputs || exit $?
        step_env "$step"; STEP_ENV+=("${CRITIC_ENV[@]}")
        "${ENV_CLEAR[@]}" "${STEP_ENV[@]}" DRY_RUN=1 bash scripts/run_final_benchmark.sh | indent ;;
      briefs)   # the briefs driver's own dry run (its judge's, above, only named the tag)
        step_env "$step"
        "${ENV_CLEAR[@]}" "${STEP_ENV[@]}" DRY_RUN=1 bash scripts/run_final_four_api_briefs.sh | indent ;;
      *) v=DRY_$step; printf '%s\n' "${!v}" | indent ;;
    esac
  done
  exit 0
fi

# ---- the real run -------------------------------------------------------------------------------------------------
mkdir -p logs
alive () { [ -f "$1" ] && ps -p "$(cat "$1")" >/dev/null 2>&1; }
snapshot () {    # $1 = driver, $2 = tag: a private copy in logs/ (its cd "$(dirname "$0")/.." lands on the repo root)
  local snap="logs/$2.$(basename "$1" .sh)_snapshot.sh"
  cp "$1" "$snap" && echo "$snap"
}
# (a pid file left by a crash or a power cut can name a process that is not ours by now: the refusal says what to do)
stale_hint () { echo "if no run is going (after a crash or a restart, say), delete $1 and run the same line again"; }
if alive "logs/$CHAIN.pid"; then
  say "this grid is already running (pid $(cat "logs/$CHAIN.pid")): not starting a second copy; $(stale_hint "logs/$CHAIN.pid")"
  exit 5
fi
for step in $ALL_STEPS; do
  wanted "$step" || continue
  if alive "logs/$(tag_for "$step").pid"; then
    say "$(tag_for "$step")'s driver is already running (pid $(cat "logs/$(tag_for "$step").pid")): not starting a second copy; $(stale_hint "logs/$(tag_for "$step").pid")"
    exit 5
  fi
done
if wanted briefs && alive "logs/$BRIEFGEN_TAG.pid"; then
  say "the briefs driver is already running: not starting a second copy; $(stale_hint "logs/$BRIEFGEN_TAG.pid")"
  exit 5
fi
echo $$ > "logs/$CHAIN.pid"
trap 'rm -f "logs/$CHAIN.pid"' EXIT
# On a Mac: keep it awake between the steps too (each step's driver keeps it awake while it runs). Does nothing where
# caffeinate is missing.
if command -v caffeinate >/dev/null 2>&1; then caffeinate -is -w $$ >/dev/null 2>&1 & fi
say "grid: $MODEL ($ROUTE API), run $RUN, cap \$$CAP_USD per configuration run, steps $(for s in $ALL_STEPS; do wanted "$s" && printf '%s ' "$s"; done)"

run_step () {    # $1 = step: runs it, returns the driver's exit code (8 = a dependency missing, 9 = no snapshot)
  local step=$1 tag snap
  tag=$(tag_for "$step")
  step_env "$step"
  case "$step" in
    critic)
      critic_inputs || return $?
      STEP_ENV+=("${CRITIC_ENV[@]}") ;;
    briefs)
      snap=$(snapshot scripts/run_final_four_api_briefs.sh "$BRIEFGEN_TAG") || return 9
      "${ENV_CLEAR[@]}" "${STEP_ENV[@]}" bash "$snap" >> "logs/$BRIEFGEN_TAG.driver.log" 2>&1
      return $? ;;
  esac
  if continuation "$step"; then   # only the statements the paused CLI run left, then one report over both parts
    snap=$(snapshot scripts/run_final_bigpilot_continue_claimfix.sh "$tag") || return 9
    "${ENV_CLEAR[@]}" "${STEP_ENV[@]}" bash "$snap" >> "logs/$tag.driver.log" 2>&1
    return $?
  fi
  snap=$(snapshot scripts/run_final_benchmark.sh "$tag") || return 9
  "${ENV_CLEAR[@]}" "${STEP_ENV[@]}" bash "$snap" >> "logs/$tag.driver.log" 2>&1
  return $?
}

for step in $ALL_STEPS; do
  wanted "$step" || continue
  tag=$(tag_for "$step")
  if [ -f "logs/$tag.reported" ]; then say "$step: already reported ($(cat "logs/$tag.reported")), skipping"; continue; fi
  # checked again now, since the CLI run of this configuration may have begun while earlier steps ran
  if line=$(route_conflict "$step"); then
    say "⛔ $line: NOT started here (one route per configuration: finish it on the Claude Code CLI). The grid stops here."
    exit 2
  fi
  if [ "$step" = briefs ]; then log=logs/$BRIEFGEN_TAG.driver.log; else log=logs/$tag.driver.log; fi
  say "$step: starting -> $log (progress: logs/$tag.progress)"
  run_step "$step"
  rc=$?
  if [ "$rc" -eq 0 ]; then say "$step DONE and reported"; continue; fi
  if [ "$rc" -eq 3 ]; then
    say "$step stopped on its spend cap (exit 3), a clean stop: every finished statement is kept. Raise CAP_USD and re-invoke this line to resume."
  else
    say "$step stopped, exit $rc (see logs/$tag.progress). The grid stops here: re-invoke this line to resume (STEPS skips a step)."
  fi
  exit "$rc"
done
say "grid finished: every step wanted is reported"
exit 0
