# Finish "+ Wrapper (claim fix)" on Claude Sonnet 5.5 through the Anthropic API. The run stopped part-way on the
# Claude Code CLI (at the 07:00 stop): the CLI answered all 1,956 scientific statements and 179 of
# the 2,009 general ones. It is continued on the API rather than redone (the difference between the CLI and the
# API key routes is small), so this asks only the other 1,830 general statements, then
# checks that the three answer files cover the benchmark once each and writes one report over all three.
# So this configuration mixes routes: every scientific answer and 179 general ones come from the CLI, the rest
#   from the API. Each prediction row names its model key (claude-sonnet-5-5-cc / claude-sonnet-5-5-api), and the
#   report's T9 lists both runs.
# The big pilot's claim fix is continued by scripts/run_final_bigpilot_continue_claimfix.sh.
#
#   CAP_USD     the API part's dollar cap (required; expected about $26-$31, i.e. €23-€28)
#   TEXT_FROM   the self-contained file (default data/final_matched_benchmark/final_matched_benchmark.jsonl)
#   WORKERS     calls in flight (default 50)
#   DRY_RUN=1   print the commands and run nothing
#
# Usage (Git Bash, from the repository root):
#   CAP_USD=40 bash scripts/run_final_four_api_continue_claimfix.sh >> logs/claimfix_api_continuation.log 2>&1
# Re-running the same line resumes: answered statements come from this part's own cache and are not paid again.
# Exit codes: 0 done (or already reported) · 2 refused before any call · 3 the cap was reached · 5 the check failed
# · anything else: the run stopped on an error (see the log).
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
# the refusal below is read back from Python's output: UTF-8, or Windows writes its "§" as a cp1252 byte
export PYTHONIOENCODING=utf-8
MODEL=${MODEL:-claude-sonnet-5-5-api}
CAP_USD=${CAP_USD:-}
TEXT_FROM=${TEXT_FROM:-data/final_matched_benchmark/final_matched_benchmark.jsonl}
WORKERS=${WORKERS:-50}
DRY_RUN=${DRY_RUN:-}

ITEMS_SCI=items/items_bandmatched_four_scientific.jsonl
ITEMS_GEN=items/items_bandmatched_four_general.jsonl
# the CLI run's two answer files (committed): scientific complete, general stopped at 179 statements
CLI_SCI=results/predictions/predictions_20261015T040127Z_condRC_effort_high.jsonl
CLI_GEN=results/predictions/predictions_20261015T044639Z_condRC_effort_high.jsonl
TAG=final_four_sonnet55api_refchecker_joint5ctx_effort_high_run1_continuation
CACHE=cache_run1_final_four_sonnet55api_refchecker_joint5ctx_effort_high_continuation
PIN=results/subsets/claimfix_api_continuation_ids_general.jsonl
TABLES=results/full_benchmarks_run/llm_with_wrapper/tables_refchecker_joint5ctx_effort_high_final_four_sonnet55_run1_cli_then_api
LOG=logs/$TAG.leg.log
mkdir -p logs

refuse () { echo "NOT STARTING: $*"; exit 2; }
[ -n "$PY" ] || refuse "no Python found (create .venv first)"
[ "$MODEL" = claude-sonnet-5-5-api ] || refuse "this continues a Sonnet 5.5 run: MODEL must be claude-sonnet-5-5-api"
# src/final_benchmark.refused_run is asked before anything is read or written, in a DRY_RUN too.
REFUSAL=$("$PY" -c "from src.final_benchmark import refused_run; print(refused_run('$MODEL', 'final', '1') or '')") \
  || refuse "could not read src/final_benchmark.refused_run"
[ -z "$REFUSAL" ] || refuse "$REFUSAL The big pilot's continuation is scripts/run_final_bigpilot_continue_claimfix.sh."
[ -n "$CAP_USD" ] || refuse "set CAP_USD, the API part's dollar cap (e.g. CAP_USD=40)"
awk -v c="$CAP_USD" 'BEGIN{exit !(c+0 > 0)}' || refuse "CAP_USD must be a positive number, got '$CAP_USD'"
for f in "$ITEMS_SCI" "$ITEMS_GEN" "$CLI_SCI" "$CLI_GEN"; do [ -f "$f" ] || refuse "$f is missing"; done
if [ -z "$DRY_RUN" ] && [ ! -f "$TEXT_FROM" ]; then refuse "the data file $TEXT_FROM is missing"; fi
if [ -d "$TABLES" ] && ls "$TABLES"/T*.md >/dev/null 2>&1; then
  echo "already reported: $TABLES"; exit 0
fi

# The statements still to answer: the general half's, minus those the CLI answered. Written once, then checked
# against a fresh computation on every start, so a changed input stops the run rather than shifting it.
"$PY" - "$ITEMS_GEN" "$CLI_GEN" "$PIN" <<'EOF' || exit 2
import json, sys
from pathlib import Path
items, cli, pin = (Path(a) for a in sys.argv[1:4])
answered = {json.loads(l)["item_id"] for l in cli.read_text(encoding="utf-8").splitlines() if l.strip()}
todo = [json.loads(l)["item_id"] for l in items.read_text(encoding="utf-8").splitlines() if l.strip()]
todo = [i for i in todo if i not in answered]
body = "".join(json.dumps({"item_id": i}) + "\n" for i in todo)
if pin.exists():
    if pin.read_text(encoding="utf-8") != body:
        sys.exit(f"NOT STARTING: {pin} no longer matches the CLI run's answers ({len(todo)} statements to ask now)")
else:
    pin.write_text(body, encoding="utf-8", newline="\n")
print(f"to ask on the API: {len(todo)} general statements (the CLI answered {len(answered)})")
EOF

# What this part already spent, as the final driver reads it: the larger of the fresh dollars the
# manifests its log names record (a billed call that never reached the cache counts there: a failure, an 8-minute cut)
# and the dollars its own cache holds (an attempt killed before it wrote its manifest still left its answers there).
# The log keeps every attempt, so every attempt's manifest is named in it. src.api_limits --run-spent.
SPENT=$("$PY" -m src.api_limits --run-spent --cache-dir "$CACHE" --logs "$LOG") \
  || refuse "could not read this part's spend so far (above)"

RUN_CMD=("$PY" -u -m src.run --model "$MODEL" --detector refchecker --claim-format triplet --joint --claim-context
         --condition RC --sub effort_high --items "$ITEMS_GEN" --item-ids-from "$PIN" --workers "$WORKERS"
         --cache-dir "$CACHE" --text-from "$TEXT_FROM" --allow-paid --max-usd "$CAP_USD" --spent-usd "$SPENT")
echo "continuation of + Wrapper (claim fix), Sonnet 5.5 · $MODEL · cap \$$CAP_USD (spent so far \$$SPENT) · workers $WORKERS"
echo "  ${RUN_CMD[*]}"
if [ -n "$DRY_RUN" ]; then
  echo "  then: check the CLI's two files + this part's answers cover the benchmark once, and report them into $TABLES"
  exit 0
fi

# On a Mac: keep it awake while this runs (a Mac that sleeps pauses the run and breaks the calls under way), and let
# the run hold more open files than macOS's default 256 (up to 50 calls in flight, each on its own connection).
# Neither does anything where caffeinate is missing or the limit is already higher.
if command -v caffeinate >/dev/null 2>&1; then caffeinate -is -w $$ >/dev/null 2>&1 & fi
nofile=$(ulimit -S -n 2>/dev/null)
if [ "$nofile" != unlimited ] && [ "$nofile" -lt 4096 ] 2>/dev/null; then ulimit -S -n 4096 2>/dev/null; fi

# the log keeps every attempt: only this attempt's lines may explain how it stopped
log_start=0
if [ -f "$LOG" ]; then log_start=$(wc -l < "$LOG" | tr -d ' '); fi
"${RUN_CMD[@]}" >> "$LOG" 2>&1
rc=$?
if [ "$rc" -ne 0 ]; then
  if tail -n +"$((log_start + 1))" "$LOG" | grep -qE "STOPPED AT THE SPEND CAP|spend cap is reached"; then
    echo "STOPPED: the \$$CAP_USD cap was reached (a clean stop). Raise CAP_USD and re-run the same line."; exit 3
  fi
  echo "STOPPED: the API part ended with exit $rc; see $LOG"; exit "$rc"
fi

# only from the runner's own "predictions      :" line: a later line can name an earlier leg's file (src/supersede.py)
API_GEN=$(grep "^predictions      :" "$LOG" | grep -o "predictions_[0-9TZ]*_condRC_effort_high\.jsonl" | tail -1)
[ -n "$API_GEN" ] && API_GEN=results/predictions/$API_GEN
[ -n "$API_GEN" ] && [ -f "$API_GEN" ] || { echo "STOPPED: could not find this part's predictions file in $LOG"; exit 5; }

echo "checking: $CLI_SCI + $CLI_GEN + $API_GEN"
if ! "$PY" -m src.final_benchmark --check-run "$CLI_SCI" "$CLI_GEN" "$API_GEN" --cache-dir "$CACHE" > "logs/$TAG.check.log" 2>&1; then
  cat "logs/$TAG.check.log"; echo "STOPPED: the coverage check failed (above): no report written"; exit 5
fi
cat "logs/$TAG.check.log"
"$PY" -m src.report \
    --items "$ITEMS_SCI" --predictions "$CLI_SCI" \
    --items "$ITEMS_GEN" --predictions "$CLI_GEN" \
    --items "$ITEMS_GEN" --predictions "$API_GEN" \
    --tables-dir "$TABLES" > "logs/$TAG.report.log" 2>&1 || { tail -20 "logs/$TAG.report.log"; echo "STOPPED: the report failed"; exit 5; }
echo "done: tables in $TABLES"
