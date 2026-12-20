# Finish "+ Wrapper (claim fix)" on Sonnet 5.5 on the big pilot. Its paused Claude Code CLI run on the full
# benchmark (stopped at the 07:00 stop) answered all 1,956 scientific statements and 179
# general ones: its answers are kept, and this asks only the big-pilot general statements it left (451), then checks
# that the three answer files cover the big pilot's 970 statements once each and writes one report over all three (the
# CLI run's files cut to the big pilot, the new part whole), with the route mix in T9.
# The route is the Anthropic API, mixed with the CLI answers, as was chosen for the full
#   benchmark: the configuration's general half then mixes CLI and API answers, and every table says so.
#
#   MODEL       claude-sonnet-5-5-api (the Anthropic API, the default) or claude-sonnet-5-5-cc (the Claude Code CLI, kept
#               for a change of plan: not the chosen route)
#   CAP_USD     the API route only, and required there: this part's dollar cap (a positive number)
#   TEXT_FROM   the self-contained file (data/final_matched_benchmark/final_matched_benchmark.jsonl); the API route reads
#               it by default, as the full benchmark's continuation does; the CLI route hydrates unless it is set
#   WORKERS     calls in flight (default 5 on the CLI, 50 on the API)
#   DRY_RUN=1   print the names and commands and run nothing (nothing written; any positive CAP_USD on the API route)
#
# Usage (from the repository root; on a Mac too: bash <file>):
#   CAP_USD=15 bash scripts/run_final_bigpilot_continue_claimfix.sh >> logs/final_bigpilot_sonnet55api_claimfix_continuation.log 2>&1
#   MODEL=claude-sonnet-5-5-cc bash scripts/run_final_bigpilot_continue_claimfix.sh >> logs/final_bigpilot_sonnet55_claimfix_continuation.log 2>&1
# Re-running the same line resumes: answered statements come from this part's own cache and are not asked again.
# On the CLI (the default route is the API; the CLI can also be chosen, through the big pilot's CLI queue
# with STEPS naming wrapper_claimfix) a spent usage window is waited out (scripts/is_window_stop.py) and the seat it
# started on is held (exit 4 on another seat: continuing there is a deliberate decision); no runs after 07:00 German
# time there by default: run it from that queue, which stops it at 07:00 unless NO_0700_STOP=1, or arm
# scripts/stop_final_four_queue_at.ps1, which stops these processes too. This driver has no clock of its own.
# One route per configuration: a continuation started on the other route (its logs are here) or reported
#   there is refused, in a dry run too.
# Exit codes: 0 done (or already reported) · 2 refused before any call · 3 the cap was reached · 4 the seat changed
# · 5 the check failed · 6 the report failed · anything else: the run stopped on an error (see the log).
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
cd "$(dirname "$0")/.." || exit 2

PY=${PY:-}
if [ -z "$PY" ]; then
  for candidate in .venv/Scripts/python.exe .venv/bin/python python python3; do   # (a Mac may have only python3)
    if [ -x "$candidate" ] || command -v "$candidate" >/dev/null 2>&1; then PY=$candidate; break; fi
  done
fi
export PYTHONIOENCODING=utf-8
MODEL=${MODEL:-claude-sonnet-5-5-api}
CAP_USD=${CAP_USD:-}
DRY_RUN=${DRY_RUN:-}
case "$MODEL" in
  claude-sonnet-5-5-cc)  ROUTE=claude ; SLUG=sonnet55 ; ROUTEWORD=cli ; WORKERS=${WORKERS:-5} ; TEXT_FROM=${TEXT_FROM:-} ;;
  claude-sonnet-5-5-api) ROUTE=anthropic ; SLUG=sonnet55api ; ROUTEWORD=api ; WORKERS=${WORKERS:-50}
                         TEXT_FROM=${TEXT_FROM:-data/final_matched_benchmark/final_matched_benchmark.jsonl} ;;
  *) echo "NOT STARTING: this continues a Sonnet 5.5 run: MODEL is claude-sonnet-5-5-cc (CLI) or claude-sonnet-5-5-api (API), not '$MODEL'"
     exit 2 ;;
esac

ITEMS_SCI=items/items_final_bigpilot_scientific.jsonl
ITEMS_GEN=items/items_final_bigpilot_general.jsonl
# the paused CLI run's two answer files (committed; src/bigpilot_reuse.py's CLAIMFIX): scientific complete, general
# stopped at 179 statements
CLI_SCI=results/predictions/predictions_20261015T040127Z_condRC_effort_high.jsonl
CLI_GEN=results/predictions/predictions_20261015T044639Z_condRC_effort_high.jsonl
TAG=final_bigpilot_${SLUG}_refchecker_joint5ctx_effort_high_run1_continuation
CACHE=cache_run1_final_bigpilot_${SLUG}_refchecker_joint5ctx_effort_high_continuation
PIN=results/subsets/claimfix_bigpilot_continuation_ids_general.jsonl
TABLES=results/full_final_bigpilot_runs/llm_with_wrapper/tables_refchecker_joint5ctx_effort_high_final_bigpilot_sonnet55_run1_cut_then_$ROUTEWORD
mkdir -p logs
PROGRESS=logs/$TAG.progress

refuse () { echo "NOT STARTING: $*"; exit 2; }
[ -n "$PY" ] || refuse "no Python found (create .venv first)"
if [ "$ROUTE" = anthropic ]; then
  [ -n "$CAP_USD" ] || refuse "set CAP_USD, this part's dollar cap (e.g. CAP_USD=15)"
  awk -v c="$CAP_USD" 'BEGIN{exit !(c+0 > 0)}' || refuse "CAP_USD must be a positive number, got '$CAP_USD'"
elif [ -n "$CAP_USD" ]; then
  refuse "CAP_USD is for the API route; the Claude Code CLI costs no money per call"
fi
for f in "$ITEMS_SCI" "$ITEMS_GEN" "$CLI_SCI" "$CLI_GEN"; do [ -f "$f" ] || refuse "$f is missing"; done
if [ -z "$DRY_RUN" ] && [ -n "$TEXT_FROM" ] && [ ! -f "$TEXT_FROM" ]; then refuse "the data file $TEXT_FROM is missing"; fi
for other in "$TABLES" "${TABLES%_then_*}_then_cli" "${TABLES%_then_*}_then_api"; do
  if [ -d "$other" ] && ls "$other"/T*.md >/dev/null 2>&1; then
    if [ "$other" = "$TABLES" ]; then echo "tag $TAG · already reported: $TABLES"; exit 0; fi
    refuse "$other is already reported: this configuration was continued on the other route"
  fi
done
if [ -f "logs/$TAG.reported" ]; then echo "tag $TAG · already reported ($(cat "logs/$TAG.reported")): $TABLES"; exit 0; fi
# One route per configuration. The other route's continuation, once it began asking, leaves its leg logs in
#   logs/ (a dry run leaves nothing; a queue's or a grid's snapshot and driver log, written before this driver decided
#   anything, do not count): it is finished on that route, never asked again on this one.
if [ "$SLUG" = sonnet55 ]; then OTHER_TAG=${TAG/_sonnet55_/_sonnet55api_}; else OTHER_TAG=${TAG/_sonnet55api_/_sonnet55_}; fi
if compgen -G "logs/$OTHER_TAG.general.leg_*.log" > /dev/null; then
  refuse "this configuration was continued on the other route (logs/$OTHER_TAG.general.leg_*.log): finish it there (one route per configuration)"
fi

# The statements still to ask: the big pilot's general half minus those the CLI run answered (every scientific one is
# answered: checked). Written once, then checked against a fresh computation, so a changed input stops the run.
if [ -n "$DRY_RUN" ]; then pin_line=$("$PY" -m src.bigpilot_reuse --claimfix-pin --dry-run) || exit 2
else pin_line=$("$PY" -m src.bigpilot_reuse --claimfix-pin) || exit 2; fi

# What this part already spent (API route), as the final driver reads it: the larger of the fresh
# dollars the manifests its leg logs name record (a billed call that never reached the cache counts there: a failure,
# an 8-minute cut) and the dollars its own cache holds (a leg killed before it wrote its manifest still left its
# answers there). src.api_limits --run-spent; a leg log that is not there yet is skipped.
SPENT=0
if [ "$ROUTE" = anthropic ]; then
  SPENT=$("$PY" -m src.api_limits --run-spent --cache-dir "$CACHE" --logs logs/"$TAG".general.leg_*.log) \
    || refuse "could not read this part's spend so far (above)"
fi

RUN_CMD=("$PY" -u -m src.run --model "$MODEL" --detector refchecker --claim-format triplet --joint --claim-context
         --condition RC --sub effort_high --items "$ITEMS_GEN" --item-ids-from "$PIN" --workers "$WORKERS"
         --cache-dir "$CACHE")
if [ -n "$TEXT_FROM" ]; then RUN_CMD+=(--text-from "$TEXT_FROM"); fi
if [ "$ROUTE" = anthropic ]; then RUN_CMD+=(--allow-paid --max-usd "$CAP_USD" --spent-usd "$SPENT"); fi
CHECK_CMD=("$PY" -m src.final_benchmark --check-run "$CLI_SCI" "$CLI_GEN" "<this part's predictions>" --cache-dir "$CACHE"
           --cut-to-bigpilot)
cap_note=
if [ "$ROUTE" = anthropic ]; then cap_note=" · cap \$$CAP_USD (spent so far \$$SPENT)"; fi
echo "tag $TAG · cache caches/$CACHE · tables $TABLES · route $ROUTE · workers $WORKERS$cap_note"
echo "  $pin_line"
echo "  general: ${RUN_CMD[*]}"
if [ -n "$DRY_RUN" ]; then
  echo "  then: ${CHECK_CMD[*]}"
  echo "  then: $PY -m src.report --cut --items $ITEMS_SCI --predictions $CLI_SCI --items $ITEMS_GEN --predictions $CLI_GEN --items $ITEMS_GEN --predictions <this part's predictions> --tables-dir $TABLES"
  exit 0
fi

stamp () { date -u +%Y-%m-%dT%H:%M:%SZ; }
note () { echo "[$(stamp)] $*" | tee -a "$PROGRESS"; }
seat () { claude auth status --json 2>/dev/null | "$PY" -c "import json,sys
try:
    d = json.load(sys.stdin); print(d.get('email', '?'), d.get('subscriptionType', '?'))
except Exception:
    print('')"; }
echo $$ > "logs/$TAG.pid"
trap 'rm -f "logs/$TAG.pid"' EXIT
# On a Mac: keep it awake while this runs, and let the run hold more open files than macOS's default 256 (up to 50
# calls in flight, each on its own connection). Neither does anything where caffeinate is missing or the limit is
# already higher.
if command -v caffeinate >/dev/null 2>&1; then caffeinate -is -w $$ >/dev/null 2>&1 & fi
nofile=$(ulimit -S -n 2>/dev/null)
if [ "$nofile" != unlimited ] && [ "$nofile" -lt 4096 ] 2>/dev/null; then ulimit -S -n 4096 2>/dev/null; fi
if [ "$ROUTE" = claude ]; then
  SEAT0=$(seat)
  [ -n "$SEAT0" ] || { note "=== could not read the Claude seat; not starting ==="; exit 4; }
  note "=== $MODEL on the Claude Code CLI · seat $SEAT0 · workers $WORKERS · $pin_line ==="
else
  note "=== $MODEL on the Anthropic API · cap \$$CAP_USD (spent so far \$$SPENT) · workers $WORKERS · $pin_line ==="
fi

if [ -f "logs/$TAG.general.done" ]; then
  note "=== the continuation's general part is already DONE ($(cat "logs/$TAG.general.done")) ==="
else
  tries=0
  while : ; do
    if [ "$ROUTE" = claude ] && [ "$(seat)" != "$SEAT0" ]; then
      note "=== the seat is now '$(seat)', not '$SEAT0'. NOT resuming; re-invoke when the seat is right. ==="; exit 4
    fi
    leg_log=logs/$TAG.general.leg_$(date -u +%Y%m%dT%H%M%SZ).log
    note "=== general: starting -> $leg_log ==="
    "${RUN_CMD[@]}" > "$leg_log" 2>&1
    rc=$?
    if [ "$rc" -eq 0 ]; then stamp > "logs/$TAG.general.done"; note "=== general: DONE ==="; break; fi
    # (the run's own cap: never the account's spend limit or its organisation's monthly cap, whose words differ, and
    # which a higher CAP_USD cannot lift: those end below as an ordinary stop)
    if [ "$ROUTE" = anthropic ] && grep -qE "STOPPED AT THE SPEND CAP|the run's spend cap is reached|SpendCapReached" "$leg_log"; then
      note "=== STOPPED: the \$$CAP_USD cap was reached (a clean stop). Raise CAP_USD and re-run the same line. ==="; exit 3
    fi
    if [ "$ROUTE" = claude ] && [ "$rc" -ne 130 ]; then
      wait_s=$("$PY" scripts/is_window_stop.py "$leg_log"); cls=$?
      if [ "$cls" -eq 0 ]; then
        tries=$((tries+1))
        [ "$tries" -ge 48 ] && { note "=== window still spent after $tries waits; stopping ==="; exit 1; }
        : "${wait_s:=900}"
        note "=== usage window spent. Waiting ${wait_s}s, then resuming. ==="
        sleep "$wait_s"; continue
      fi
    fi
    note "=== STOPPED: the continuation ended with exit $rc; see $leg_log. Re-invoke this same line to resume. ==="
    exit "$rc"
  done
fi

# the API route's spend, as the final driver ends its runs (the larger of the manifests and the cache, as on resume)
if [ "$ROUTE" = anthropic ]; then
  spent_now=$("$PY" -m src.api_limits --run-spent --cache-dir "$CACHE" --logs logs/"$TAG".general.leg_*.log) || spent_now="?"
  note "=== spend on this run: \$$spent_now of the \$$CAP_USD cap (list prices on the responses' own usage) ==="
fi

# this part's predictions file: the newest leg's (a resume mints a new file holding every statement so far). The name
# alone is read, so a leg log written with either separator works. Only from the runner's own "predictions      :"
# line: src.run moves an earlier leg's file aside at the end of a run (src/supersede.py), so the log then names that
# older file on the lines after it, and the last name in the log is not this leg's.
log=$(ls -t logs/"$TAG".general.leg_*.log 2>/dev/null | head -1)
NEW_GEN=
if [ -n "$log" ]; then
  NEW_GEN=$(grep "^predictions      :" "$log" | grep -o "predictions_[0-9TZ]*_condRC_effort_high\.jsonl" | tail -1)
fi
[ -n "$NEW_GEN" ] && NEW_GEN=results/predictions/$NEW_GEN
[ -n "$NEW_GEN" ] && [ -f "$NEW_GEN" ] || { note "=== could not find this part's predictions file in $log ==="; exit 5; }

note "=== checking: $CLI_SCI + $CLI_GEN (cut) + $NEW_GEN against the big pilot ==="
if ! "$PY" -m src.final_benchmark --check-run "$CLI_SCI" "$CLI_GEN" "$NEW_GEN" --cache-dir "$CACHE" --cut-to-bigpilot \
     > "logs/$TAG.check.log" 2>&1; then
  tee -a "$PROGRESS" < "logs/$TAG.check.log"; note "=== the coverage check FAILED (above): no report written ==="; exit 5
fi
tee -a "$PROGRESS" < "logs/$TAG.check.log"
"$PY" -m src.report --cut \
    --items "$ITEMS_SCI" --predictions "$CLI_SCI" \
    --items "$ITEMS_GEN" --predictions "$CLI_GEN" \
    --items "$ITEMS_GEN" --predictions "$NEW_GEN" \
    --tables-dir "$TABLES" > "logs/$TAG.report.log" 2>&1 || { tail -20 "logs/$TAG.report.log"; note "=== the report FAILED ==="; exit 6; }
stamp > "logs/$TAG.reported"
note "=== REPORTED: $TABLES (the CLI run's answers cut to the big pilot + this part's $ROUTEWORD answers) ==="
exit 0
