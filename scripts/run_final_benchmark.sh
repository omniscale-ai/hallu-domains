# One configuration, one run, on the final matched benchmark (option 4):
# the scientific half, then the general half, both with one fresh cache; then the check that both halves are
# complete and the cache holds only this run's answers; then one report holding both versions' tables
# (three_class_version/ and complete_version/). One run serves both versions.
#
# Configure with environment variables (run{N} goes in every name):
#   RUN         1, 2, 3 ...                                                                 (required)
#   MODEL       claude-sonnet-5-5-cc, or claude-opus-5-5-cc (plain only); no Nemotron, no MiMo              (required)
#               The direct API routes (an API key; never OpenRouter and never the Claude Code CLI), every configuration:
#               claude-sonnet-5-5-api and claude-opus-5-5-api (ROUTE anthropic), gpt-6-luna (ROUTE openai); 50 workers
#   SUB         --sub: effort_high, effort_xhigh, thinking_on ...                            (required)
#   MODEL_SLUG  the model in names: sonnet55, mimo_v26pro; for an API route one of its own (sonnet55api, opus55api,
#               luna): never a CLI run's slug, whose .done / .reported markers would make this driver skip a half or
#               report that other run (logs/<TAG>.model refuses the clash)                   (required)
#   LABEL       the configuration in names (default: $SUB; summary_graph with SUMMARY_GRAPH=1), e.g.
#               effort_xhigh_rationale. A lenient + list run (a condition in src/final_benchmark.LENIENT_OF's values:
#               AN, ARN, ACN, BRN; or the summary graph without ORIGINAL_PROMPT) always gets `_lenient2` appended, so
#               it can never take an original-prompt run's names
#   COND        --condition (default: the plain detector's, src/final_benchmark.PLAIN_CONDITION = AN, the lenient +
#               list prompt; "A" with ORIGINAL_PROMPT=1). Every configuration runs its lenient + list
#               version: AN plain, ARN rationale, ACN critic, BRN briefs judge (the summary graph's judges switch by
#               themselves). RC (the RefChecker wrapper) keeps RefChecker's own prompts and is not switched.
#   ORIGINAL_PROMPT=1  run an original prompt deliberately (COND=A, AR, AC or BR; the summary graph's original
#               judges): without it those conditions are refused here, so a full run cannot start on the wrong
#               prompt by accident. Passes --original-prompt to src.run / the summary-graph runner.
#   DETECTOR    the results folder (default: from COND, src/paths.py); llm_with_wrapper for RefChecker
#   EXTRA       further src.run flags (default --pilot), e.g. "--pilot --detector refchecker --claim-format
#               triplet --joint" or "--pilot --briefs results/briefs/briefs_final_four_sonnet55.jsonl"
#   WORKERS     default 5 on the Claude subscription, 50 on MiMo (a full-arm run) and on the API routes
#   CAP_USD     a paid model (MiMo): the dollar cap for this run. Required: the run refuses without it,
#               refuses to start if the key has less than it left, and starts the general half only if twice
#               the spend so far stays under it.
#               An API route: the same cap, enforced by the client instead of the OpenRouter key. Required, a positive
#               dollar amount (exit 2 without it, in a DRY_RUN too). Every process is given `--allow-paid --max-usd
#               $CAP_USD --spent-usd <what this run's earlier legs already billed>`, so one cap covers both halves and
#               every resume. A spent cap is a clean stop (exit 3): every finished statement is kept; re-invoke this
#               same line with a higher CAP_USD to resume. It is a stop line, not an exact budget: requests already in
#               flight when it is reached finish and bill (up to one call per worker).
#   ITEM_IDS_FROM_scientific / ITEM_IDS_FROM_general   --item-ids-from per half; the critic (COND=ACN, or AC)
#               needs them: each half's newest first-pass predictions file (ARN for ACN, AR for AC: src.run refuses
#               a mixed pair)
#   SKIP_ITEMS  statements recorded as time-limit skips without a call (src.run --skip-item)
#   TEXT_FROM   the final benchmark's self-contained file (data/final_matched_benchmark/final_matched_benchmark.jsonl),
#               read instead of hydrating the original datasets: --text-from to src.run, to the API
#               routes' src.summary_graph.run and to the Claude Code CLI's summary-graph runner
#               (src/summary_graph_runners/run_summary_graph_claude_mirror.py); every text is checked against the committed
#               digests either way. Refused with MiMo's summary-graph runner (src/summary_graph_runners/run_summary_graph_nemotron.py),
#               which cannot read it
#   SUMMARY_GRAPH=1  run the summary graph (graph + both judges) through its own runner instead of
#               src.run (python -m src.summary_graph.run / .report on the API routes); GEN_SUB is its drawing arm
#               (default effort_medium; thinking_on on MiMo), SUB the judges'
#   JUDGES      the summary graph only: which judges to ask AND report, comma-separated, SGD (graph + document)
#               and/or SGO (graph only). The final grid has the graph + document judge only, so
#               its run passes JUDGES=SGD. Unset: both. Passed as --judges to the runner and the report
#   PILOT=1     run the final-benchmark pilot instead (items/items_final_pilot_<half>.jsonl, 300 + 300
#               verbatim rows of the benchmark): the same checks and report, "final_pilot" in every name, and
#               the tables under results/full_final_pilot_runs/
#   BIGPILOT=1  run the big pilot instead (items/items_final_bigpilot_<half>.jsonl, 479 + 491 verbatim rows of
#               the benchmark, the statement set the paper reports): the same checks and report, "final_bigpilot" in
#               every name, the tables under results/full_final_bigpilot_runs/. Refused together with PILOT=1. A
#               configuration reuse already covers (plain Sonnet 5.5, plain Opus 5.5, + Wrapper: src.bigpilot_reuse)
#               would be asked all over again here: this driver never skips it by itself
#               GPT-6 Luna's pilot run 1 is its big-pilot run cut to the pilot (src.report --cut), never a fresh
#               run: refused with PILOT=1 RUN=1 (src/final_benchmark.refused_run); its other pilot runs are not
#   DRY_RUN=1   print the names and commands, run nothing
#
# Names (final_pilot / final_bigpilot in place of final_four, and full_final_pilot_runs / full_final_bigpilot_runs in
# place of full_benchmarks_run, with PILOT=1 / BIGPILOT=1):
#   cache   caches/cache_run${RUN}_final_four_${MODEL_SLUG}_${LABEL}      (fresh: refused if another run filled it)
#   tables  results/full_benchmarks_run/${DETECTOR}/tables_${LABEL}_final_four_${MODEL_SLUG}_run${RUN}
#   logs    logs/final_four_${MODEL_SLUG}_${LABEL}_run${RUN}.*
#
# Example (plain Sonnet 5.5 on the lenient + list prompt, run 1; COND=A ORIGINAL_PROMPT=1 for the original):
#   RUN=1 MODEL=claude-sonnet-5-5-cc SUB=effort_high MODEL_SLUG=sonnet55 \
#   bash scripts/run_final_benchmark.sh >> logs/final_four_sonnet55_effort_high_lenient2_run1.driver.log 2>&1
#
# Resumable: a half that finished leaves logs/<TAG>.<half>.done and is skipped; finished answers are in the
# run's cache, so a resume re-pays for nothing. On the Claude subscription a spent usage window is waited out
# (scripts/is_window_stop.py) and the run resumes; the seat it started on is recorded, and it never resumes on
# another seat (exit 4: continuing there is a deliberate decision). Any other non-zero exit stops it: re-invoke the
# same line.
# Every resume leg mints a new run id and a new predictions file holding every statement finished so far;
# the report reads each half's newest file (from its newest leg log).
#
# The API routes (claude-*-api, gpt-*) have no Claude seat and no usage window, so there is no seat guard and no
# window wait: a 429 is waited out inside the client (every worker pauses at one shared gate), and any other stop is the
# same "re-invoke this line". What is spent so far is read from this run's own files when each leg starts: the larger of
#   (a) the fresh dollars the manifests named in this run's leg logs record, and the summary graph's state files
#       (python -m src.api_limits --spent), and
#   (b) the dollars its own cache holds (a killed leg never wrote its manifest's api_usage, but its answers are cached).
# Exit 3 = the cap is spent. logs/<TAG>.model records which model owns a tag: a tag first used by another model, or by
# a Claude subscription / MiMo run, is refused (exit 2).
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
: "${RUN:?set RUN}" "${MODEL:?set MODEL}" "${SUB:?set SUB}" "${MODEL_SLUG:?set MODEL_SLUG}"
# the venv's interpreter: Windows layout first (this repo's), then POSIX, then whatever `python` is (a Mac may
# have only `python3` outside a venv)
if [ -z "${PY:-}" ]; then
  if [ -x .venv/Scripts/python.exe ]; then PY=.venv/Scripts/python.exe
  elif [ -x .venv/bin/python ]; then PY=.venv/bin/python
  elif command -v python >/dev/null 2>&1; then PY=python
  else PY=python3; fi
fi
export PYTHONIOENCODING=utf-8
EXTRA=${EXTRA:---pilot}
CAP_USD=${CAP_USD:-}
SKIP_ITEMS=${SKIP_ITEMS:-}
SUMMARY_GRAPH=${SUMMARY_GRAPH:-}
JUDGES=${JUDGES:-}
ORIGINAL_PROMPT=${ORIGINAL_PROMPT:-}
TEXT_FROM=${TEXT_FROM:-}
# Every configuration of the final grid runs the lenient + list prompt. The
#   conditions are named in one place, src/final_benchmark.LENIENT_OF (original -> lenient: A -> AN, AR -> ARN,
#   AC -> ACN, BR -> BRN); the plain detector's (PLAIN_CONDITION, AN) is the default COND. An original condition
#   is refused unless ORIGINAL_PROMPT=1 (and src.run refuses it again on these files without --original-prompt):
#   a full run on the wrong prompt is an expensive mistake that raises no error. The originals are kept unchanged.
if [ -n "$ORIGINAL_PROMPT" ]; then
  COND=${COND:-A}
else
  COND=${COND:-$("$PY" -c "from src.final_benchmark import PLAIN_CONDITION as C; print(C)")}
fi
if [ -z "$COND" ]; then echo "could not read src/final_benchmark.PLAIN_CONDITION; not starting"; exit 2; fi
LENIENT_CONDS=$("$PY" -c "from src.final_benchmark import LENIENT_OF; print(' '.join(LENIENT_OF.values()))")
ORIGINAL_CONDS=$("$PY" -c "from src.final_benchmark import LENIENT_OF; print(' '.join(LENIENT_OF))")
if [ -z "$LENIENT_CONDS" ] || [ -z "$ORIGINAL_CONDS" ]; then
  echo "could not read src/final_benchmark.LENIENT_OF; not starting"; exit 2
fi
if [ -z "$SUMMARY_GRAPH" ]; then
  case " $ORIGINAL_CONDS " in
    *" $COND "*)
      if [ -z "$ORIGINAL_PROMPT" ]; then
        LENIENT_VERSION=$("$PY" -c "from src.final_benchmark import LENIENT_OF; print(LENIENT_OF['$COND'])")
        echo "COND=$COND is an ORIGINAL prompt: on the final benchmark this configuration runs its lenient + list" \
             "version ($LENIENT_VERSION). Set ORIGINAL_PROMPT=1 to run the original deliberately. Not starting."
        exit 2
      fi ;;
    *)
      if [ -n "$ORIGINAL_PROMPT" ]; then
        echo "ORIGINAL_PROMPT=1 selects the original prompt of $ORIGINAL_CONDS; COND=$COND is not one of them. Not starting."
        exit 2
      fi ;;
  esac
fi
# A lenient + list run carries `_lenient2` in its names, appended even to a LABEL you pass: it must never reuse
#   an original-prompt run's names, whose .done / .reported markers would make this driver skip both halves and
#   report the old run as this one. For the same reason the summary graph defaults to `summary_graph`, never to the
#   plain run's $SUB; its judges are the lenient + list prompt's here unless ORIGINAL_PROMPT=1.
LENIENT_RUN=
if [ -n "$SUMMARY_GRAPH" ]; then
  LABEL=${LABEL:-summary_graph}
  if [ -z "$ORIGINAL_PROMPT" ]; then LENIENT_RUN=1; fi
else
  LABEL=${LABEL:-$SUB}
  case " $LENIENT_CONDS " in *" $COND "*) LENIENT_RUN=1 ;; esac
fi
if [ -n "$LENIENT_RUN" ]; then
  case "$LABEL" in *_lenient2) ;; *) LABEL=${LABEL}_lenient2 ;; esac
fi
if [ -n "$SUMMARY_GRAPH" ]; then
  if [ -n "$LENIENT_RUN" ]; then PROMPT="summary graph, lenient + list judges"; else PROMPT="summary graph, ORIGINAL judges"; fi
elif [ -n "$LENIENT_RUN" ]; then PROMPT="lenient + list, cond$COND"
elif [ -n "$ORIGINAL_PROMPT" ]; then PROMPT="ORIGINAL, cond$COND"
else PROMPT="its own prompts, cond$COND"
fi
original_flags=()
if [ -n "$ORIGINAL_PROMPT" ]; then original_flags=(--original-prompt); fi
# the summary graph's judges (JUDGES): checked here, so a typo stops the run before anything is called or written
judge_flags=()
if [ -n "$JUDGES" ]; then
  if [ -z "$SUMMARY_GRAPH" ]; then echo "JUDGES is for the summary graph (SUMMARY_GRAPH=1) only. Not starting."; exit 2; fi
  if [ -z "${JUDGES//[ ,]/}" ]; then echo "JUDGES='$JUDGES' names no judge. Not starting."; exit 2; fi
  for j in ${JUDGES//,/ }; do
    case "$j" in
      SGD|SGO) ;;
      *) echo "JUDGES takes SGD and/or SGO, comma-separated; got '$JUDGES'. Not starting."; exit 2 ;;
    esac
  done
  judge_flags=(--judges "$JUDGES")
  PROMPT="$PROMPT, judges $JUDGES only"
fi
DRY_RUN=${DRY_RUN:-}
PILOT=${PILOT:-}
BIGPILOT=${BIGPILOT:-}
if [ -n "$PILOT" ] && [ -n "$BIGPILOT" ]; then
  echo "PILOT=1 and BIGPILOT=1 name two statement sets (the final-benchmark pilot and the big pilot): set one. Not starting."
  exit 2
fi
if [ -n "$PILOT" ]; then
  ITEMS_STEM=items/items_final_pilot_ ; BENCH=final_pilot ; TIER=full_final_pilot_runs ; SG_BENCH=final_pilot
elif [ -n "$BIGPILOT" ]; then
  # the big pilot, the statement set the paper reports
  ITEMS_STEM=items/items_final_bigpilot_ ; BENCH=final_bigpilot ; TIER=full_final_bigpilot_runs ; SG_BENCH=final_bigpilot
else
  ITEMS_STEM=items/items_bandmatched_four_ ; BENCH=final_four ; TIER=full_benchmarks_run ; SG_BENCH=final
fi
# src/final_benchmark.refused_run says whether this run may be made (every model runs on every statement set except
#   GPT-6 Luna's pilot run 1). Asked here, in a DRY_RUN too, before anything is read or written.
if [ -n "$PILOT" ]; then STATEMENT_SET=pilot; elif [ -n "$BIGPILOT" ]; then STATEMENT_SET=bigpilot; else STATEMENT_SET=final; fi
REFUSAL=$("$PY" -c "from src.final_benchmark import refused_run; print(refused_run('$MODEL', '$STATEMENT_SET', '$RUN') or '')") \
  || { echo "could not read src/final_benchmark.refused_run; not starting"; exit 2; }
if [ -n "$REFUSAL" ]; then echo "$REFUSAL Not starting."; exit 2; fi
API=      # 1 on the two DIRECT API routes (an API key, billed per call, capped by CAP_USD)
SPENT=0   # dollars this run's earlier legs already billed (API routes only; read again when each leg starts)
case "$MODEL" in
  claude-*-cc) ROUTE=claude ; WORKERS=${WORKERS:-5} ; GEN_SUB=${GEN_SUB:-effort_medium} ;;
  claude-*-api) ROUTE=anthropic ; API=1 ; WORKERS=${WORKERS:-50} ; GEN_SUB=${GEN_SUB:-effort_medium} ;;
  gpt-*)       ROUTE=openai ; API=1 ; WORKERS=${WORKERS:-50} ; GEN_SUB=${GEN_SUB:-effort_medium} ;;
  mimo-*)      ROUTE=openrouter ; WORKERS=${WORKERS:-50} ; GEN_SUB=${GEN_SUB:-thinking_on} ;;
  nemotron*)   echo "Nemotron is not in the final analysis; not starting"; exit 2 ;;
  *)           echo "unknown model $MODEL for the final benchmark; not starting"; exit 2 ;;
esac
if [ -n "$TEXT_FROM" ] && [ -n "$SUMMARY_GRAPH" ] && [ "$ROUTE" = openrouter ]; then
  echo "TEXT_FROM: MiMo's summary-graph runner (src/summary_graph_runners/run_summary_graph_nemotron.py) cannot read the self-contained" \
       "file (src.run, the API routes' src.summary_graph.run and the Claude Code CLI's runner can). Not starting."
  exit 2
fi
if [ -n "$API" ]; then
  # the name chose the route; the registry says which API a model is really on
  REGISTERED=$("$PY" -c "from src.models import MODELS; s = MODELS.get('$MODEL'); print(s.provider_api if s else '')")
  if [ "$REGISTERED" != "$ROUTE" ]; then
    echo "$MODEL is not registered on the $ROUTE API route in src/models.py (it says '${REGISTERED:-not registered}'); not starting"
    exit 2
  fi
  # a paid direct-API run never starts without a cap: refused in a DRY_RUN too, so a rehearsal shows the gap
  if [ -z "$CAP_USD" ]; then
    echo "$MODEL is PAID (an API key bills every call): set CAP_USD to the dollar cap for THIS run. Not starting."
    exit 2
  fi
  if ! [[ "$CAP_USD" =~ ^([0-9]+\.?[0-9]*|\.[0-9]+)$ ]] || ! awk -v c="$CAP_USD" 'BEGIN{exit !(c + 0 > 0)}'; then
    echo "CAP_USD='$CAP_USD' is not a positive dollar amount (a plain number such as 25 or 12.50). Not starting."
    exit 2
  fi
fi
if [ -n "$SUMMARY_GRAPH" ]; then
  DETECTOR=${DETECTOR:-llm_with_summary_graph}
else
  DETECTOR=${DETECTOR:-$("$PY" -c "from src.paths import DETECTOR_BY_CONDITION as D; print(D['$COND'])")}
fi
TAG=${BENCH}_${MODEL_SLUG}_${LABEL}_run${RUN}
CACHE=cache_run${RUN}_${BENCH}_${MODEL_SLUG}_${LABEL}
TABLES=results/$TIER/$DETECTOR/tables_${LABEL}_${BENCH}_${MODEL_SLUG}_run${RUN}
PAID=$("$PY" -c "from src.models import get_model; print(0 if get_model('$MODEL').is_free else 1)")
skip_flags=()
for id in $SKIP_ITEMS; do skip_flags+=(--skip-item "$id"); done
# Which model owns this tag (API routes). A clash is refused before anything is read or written, in a DRY_RUN too:
#   the other run's .started / .done / .reported markers would make this driver skip a half or report that run.
if [ -n "$API" ]; then
  if [ -f "logs/$TAG.model" ]; then
    owner=$(tr -d '\r\n' < "logs/$TAG.model")
    if [ "$owner" != "$MODEL" ]; then
      echo "logs/$TAG.model says this tag belongs to '$owner', not $MODEL: give this run a MODEL_SLUG of its own. Not starting."
      exit 2
    fi
  else
    for marker in started reported scientific.done general.done; do
      if [ -f "logs/$TAG.$marker" ]; then
        echo "logs/$TAG.$marker exists but logs/$TAG.model does not: this tag was used by a run that is not on an API route" \
             "(a Claude subscription or MiMo run?). Give this run a MODEL_SLUG of its own (sonnet55api, opus55api, luna). Not starting."
        exit 2
      fi
    done
  fi
fi
mkdir -p logs
PROGRESS=logs/$TAG.progress
stamp () { date -u +%Y-%m-%dT%H:%M:%SZ; }
note () { echo "[$(stamp)] $*" | tee -a "$PROGRESS"; }
key_usage () { "$PY" -m src.quota --planned-calls 1 2>/dev/null | awk '/^ *usage / {print $3}'; }
key_left () { "$PY" -m src.quota --planned-calls 1 2>/dev/null | awk '/limit remaining/ {print $4}'; }
seat () { claude auth status --json 2>/dev/null | "$PY" -c "import json,sys
try:
    d = json.load(sys.stdin); print(d.get('email', '?'), d.get('subscriptionType', '?'))
except Exception:
    print('')"; }
# (a name starting with '.' is no entry: macOS writes '._<name>' beside a file on exFAT disks and network shares, as
# check_run and src.api_check also know)
cache_entries () { "$PY" -c "from src.paths import resolve_cache_dir as r; p=r('$CACHE'); print(sum(1 for f in p.rglob('*.json') if not f.name.startswith('.')) if p.is_dir() else 0)"; }
# API routes: what this run's earlier legs billed, in dollars (list prices on each response's own usage) -- the larger of
#   (a) the fresh dollars in the files that record them: the manifest each leg log names (src.run, src.generate_briefs)
#       and, for the summary graph, which has no manifests, each half's state file (the fresh dollars over every leg,
#       discarded re-asks included); both in the shape `python -m src.api_limits --spent` reads, and
#   (b) the dollars this run's own cache holds -- every entry in it was a paid call of this run (the cache is
#       fresh), and a leg killed before it wrote its manifest's api_usage still left its answers there.
# The summary graph's state files are asked of the runner itself (--print-state-path), once, here.
SG_STATE_PATHS=()
if [ -n "$API" ] && [ -n "$SUMMARY_GRAPH" ]; then
  for half in scientific general; do
    state=$("$PY" -m src.summary_graph.run --print-state-path --items "${ITEMS_STEM}$half.jsonl" --tag "run$RUN" \
              --cache-dir "$CACHE" --model "$MODEL" --gen-sub "$GEN_SUB" --judge-sub "$SUB" 2>/dev/null | tail -1 | tr -d '\r')
    if [ -n "$state" ]; then SG_STATE_PATHS+=("$state"); fi
  done
fi
cache_spend () { "$PY" -c "import json
from src.paths import resolve_cache_dir as r
p = r('$CACHE'); total = 0.0
if p.is_dir():
    for f in p.rglob('*.json'):
        try:
            entry = json.loads(f.read_text(encoding='utf-8'))
            cost = entry.get('cost_usd')
            if cost is None:
                cost = (entry.get('usage_cost') or {}).get('usd')
            total += float(cost or 0.0)
        except (OSError, ValueError, TypeError, AttributeError):
            pass
print(f'{total:.6f}')"; }
spent_so_far () {
  local f m manifests=() from_manifests=0 from_cache
  for f in logs/"$TAG".*.leg_*.log; do
    [ -f "$f" ] || continue
    while IFS= read -r m; do
      m=$(printf '%s' "$m" | tr -d '\r' | tr '\\' '/')
      [ -f "$m" ] && manifests+=("$m")
    done < <(grep -h "^manifest written BEFORE the first call: " "$f" | sed 's/^manifest written BEFORE the first call: //')
  done
  for m in "${SG_STATE_PATHS[@]}"; do
    m=$(printf '%s' "$m" | tr '\\' '/')
    [ -f "$m" ] && manifests+=("$m")
  done
  if [ "${#manifests[@]}" -gt 0 ]; then from_manifests=$("$PY" -m src.api_limits --spent "${manifests[@]}") || return 1; fi
  from_cache=$(cache_spend) || return 1
  awk -v a="$from_manifests" -v b="$from_cache" 'BEGIN{printf "%.6f", (a + 0 > b + 0 ? a : b)}'
}

half_cmd () {   # the command for one half, as an array in CMD
  local half=$1 ids_var=ITEM_IDS_FROM_$1
  local ids_flags=()
  if [ -n "${!ids_var:-}" ]; then ids_flags=(--item-ids-from "${!ids_var}"); fi
  if [ -n "$SUMMARY_GRAPH" ]; then
    if [ "$ROUTE" = claude ]; then
      CMD=("$PY" -u -m src.summary_graph_runners.run_summary_graph_claude_mirror --items "${ITEMS_STEM}$half.jsonl"
           --tag "run$RUN" --cache-dir "$CACHE" --model "$MODEL" --gen-sub "$GEN_SUB" --judge-sub "$SUB"
           --workers "$WORKERS" "${original_flags[@]}" "${judge_flags[@]}")
      # the runner's --text-from (unset: it hydrates)
      if [ -n "$TEXT_FROM" ]; then CMD+=(--text-from "$TEXT_FROM"); fi
    elif [ -n "$API" ]; then
      # the package port of the same runner (the CLI runner's flags); the client enforces the cap
      CMD=("$PY" -u -m src.summary_graph.run --items "${ITEMS_STEM}$half.jsonl"
           --tag "run$RUN" --cache-dir "$CACHE" --model "$MODEL" --gen-sub "$GEN_SUB" --judge-sub "$SUB"
           --workers "$WORKERS" "${original_flags[@]}" "${judge_flags[@]}"
           --allow-paid --max-usd "$CAP_USD" --spent-usd "$SPENT")
      if [ -n "$TEXT_FROM" ]; then CMD+=(--text-from "$TEXT_FROM"); fi
    else
      CMD=("$PY" -u -m src.summary_graph_runners.run_summary_graph_nemotron --model "$MODEL" --gen-sub "$GEN_SUB" --judge-sub "$SUB"
           --items "${ITEMS_STEM}$half.jsonl" --tag "run$RUN" --cache-dir "$CACHE"
           --reasoning-dir "$TABLES" --daily-budget 950 --workers "$WORKERS" --allow-paid "${original_flags[@]}"
           "${judge_flags[@]}")
    fi
  else
    # shellcheck disable=SC2206  # EXTRA is a flag list, split on purpose
    CMD=("$PY" -u -m src.run --model "$MODEL" --condition "$COND" --sub "$SUB"
         --items "${ITEMS_STEM}$half.jsonl" --workers "$WORKERS" --cache-dir "$CACHE"
         $EXTRA "${ids_flags[@]}" "${skip_flags[@]}" "${original_flags[@]}")
    if [ "$ROUTE" = openrouter ]; then CMD+=(--reasoning-dir "$TABLES"); fi
    if [ "$PAID" = 1 ]; then CMD+=(--allow-paid); fi
    if [ -n "$API" ]; then CMD+=(--max-usd "$CAP_USD" --spent-usd "$SPENT"); fi
    if [ -n "$TEXT_FROM" ]; then CMD+=(--text-from "$TEXT_FROM"); fi
  fi
}

if [ -n "$DRY_RUN" ]; then
  cap_note=
  if [ -n "$API" ]; then
    SPENT=$(spent_so_far) || { echo "could not read this run's spend so far; not starting"; exit 1; }
    cap_note=" · cap \$$CAP_USD (spent so far \$$SPENT)"
  fi
  echo "tag $TAG · cache caches/$CACHE · tables $TABLES · route $ROUTE · paid $PAID · workers $WORKERS · prompt $PROMPT$cap_note"
  for half in scientific general; do half_cmd "$half"; echo "  $half: ${CMD[*]}"; done
  if [ -n "$API" ]; then echo "  (--spent-usd is read again from this run's manifests and cache when each half starts)"; fi
  exit 0
fi

if [ -n "$TEXT_FROM" ] && [ ! -f "$TEXT_FROM" ]; then echo "TEXT_FROM=$TEXT_FROM is not a file. Not starting."; exit 2; fi
if [ -n "$API" ]; then echo "$MODEL" > "logs/$TAG.model"; fi
echo $$ > "logs/$TAG.pid"
trap 'rm -f "logs/$TAG.pid"' EXIT
# On a Mac: keep it awake while this runs (a Mac that sleeps pauses the run and breaks the calls under way), and let
# the run hold more open files than macOS's default 256 (up to 50 calls in flight, each on its own connection).
# Neither does anything where caffeinate is missing or the limit is already higher.
if command -v caffeinate >/dev/null 2>&1; then caffeinate -is -w $$ >/dev/null 2>&1 & fi
nofile=$(ulimit -S -n 2>/dev/null)
if [ "$nofile" != unlimited ] && [ "$nofile" -lt 4096 ] 2>/dev/null; then ulimit -S -n 4096 2>/dev/null; fi

# A fresh cache. On the first launch it must be empty; afterwards it is this run's own.
if [ ! -f "logs/$TAG.started" ]; then
  n=$(cache_entries)
  if [ "$n" != 0 ]; then
    note "=== caches/$CACHE already holds $n answers and this run has never started: another run filled it. Not starting. ==="
    exit 2
  fi
  stamp > "logs/$TAG.started"
fi
if [ -n "$API" ]; then
  note "=== $MODEL on the $ROUTE API · cap \$$CAP_USD · workers $WORKERS ==="
elif [ "$PAID" = 1 ]; then
  if [ -z "$CAP_USD" ]; then note "=== $MODEL is PAID: set CAP_USD to the cap for this run. Not starting. ==="; exit 2; fi
  USAGE_START_FILE=logs/$TAG.usage_start
  if [ ! -f "$USAGE_START_FILE" ]; then
    left=$(key_left); u0=$(key_usage)
    if [ -z "$left" ] || [ -z "$u0" ]; then note "=== could not read the key's usage/limit; not starting ==="; exit 1; fi
    if awk -v l="$left" -v c="$CAP_USD" 'BEGIN{exit !(l < c)}'; then
      note "=== the key has \$$left left, less than this run's \$$CAP_USD cap; not starting ==="; exit 3
    fi
    echo "$u0" > "$USAGE_START_FILE"
  fi
  USAGE_START=$(cat "$USAGE_START_FILE")
  note "=== key usage at start \$$USAGE_START · cap \$$CAP_USD ==="
fi
if [ "$ROUTE" = claude ]; then
  SEAT0=$(seat)
  if [ -z "$SEAT0" ]; then note "=== could not read the Claude seat; not starting ==="; exit 4; fi
  note "=== seat at start: $SEAT0 ==="
fi

for half in scientific general; do
  done_marker=logs/$TAG.$half.done
  if [ -f "$done_marker" ]; then note "=== $half : already DONE ($(cat "$done_marker")), skipping ==="; continue; fi
  if [ "$half" = general ] && [ "$PAID" = 1 ] && [ -z "$API" ]; then
    spent=$(awk -v a="$(key_usage)" -v b="$USAGE_START" 'BEGIN{printf "%.4f", a-b}')
    if awk -v s="$spent" -v c="$CAP_USD" 'BEGIN{exit !(2*s > c)}'; then
      note "=== SPEND GUARD: \$$spent spent so far; twice that exceeds the \$$CAP_USD cap. General half NOT started. ==="
      exit 3
    fi
    note "=== spend so far \$$spent (x2 within the \$$CAP_USD cap) ==="
  fi
  ids_var=ITEM_IDS_FROM_$half
  if [ -n "${!ids_var:-}" ] && [ ! -f "${!ids_var}" ]; then note "=== $half : $ids_var ${!ids_var} MISSING; stopping ==="; exit 1; fi
  if [ -z "$SUMMARY_GRAPH" ] && { [ "$COND" = AC ] || [ "$COND" = ACN ]; } && [ -z "${!ids_var:-}" ]; then
    note "=== $half : COND=$COND needs $ids_var (its first pass); stopping ==="; exit 1
  fi
  if [ -n "$API" ]; then
    # one cap for the whole run: this process starts with what every earlier leg (both halves) already billed
    SPENT=$(spent_so_far) || { note "=== could not read this run's spend so far; not starting the $half half ==="; exit 1; }
    if awk -v s="$SPENT" -v c="$CAP_USD" 'BEGIN{exit !(s + 0 >= c + 0)}'; then
      note "=== SPEND CAP: \$$SPENT of the \$$CAP_USD cap is already spent. The $half half NOT started." \
           "Re-invoke this same line with a higher CAP_USD to continue. ==="
      exit 3
    fi
    note "=== spend so far \$$SPENT of the \$$CAP_USD cap ==="
  fi
  half_cmd "$half"
  tries=0
  while : ; do
    if [ "$ROUTE" = claude ] && [ "$(seat)" != "$SEAT0" ]; then
      note "=== $half : the seat is now '$(seat)', not '$SEAT0'. NOT resuming; re-invoke when the seat is right. ==="
      exit 4
    fi
    leg_log=logs/$TAG.$half.leg_$(date -u +%Y%m%dT%H%M%SZ).log
    note "=== $half ($MODEL, $PROMPT, $SUB, workers $WORKERS): starting -> $leg_log ==="
    start=$(date +%s)
    "${CMD[@]}" > "$leg_log" 2>&1
    rc=$?; end=$(date +%s)
    if [ "$rc" -eq 0 ]; then stamp > "$done_marker"; note "=== $half : DONE in $((end-start))s ==="; break; fi
    # (the run's own cap only: the account's spend limit and its organisation's monthly cap say so in other words, and
    # a higher CAP_USD cannot lift them, so they end below as an ordinary stop)
    if [ -n "$API" ] && grep -qE "the run's spend cap is reached|STOPPED AT THE SPEND CAP|SpendCapReached" "$leg_log"; then
      # the client's SpendGuard stopped the leg: a clean stop, every finished statement is in the cache
      spent_now=$(spent_so_far) || spent_now="?"
      note "=== $half : SPEND CAP reached after $((end-start))s (\$$spent_now of the \$$CAP_USD cap). A clean stop:" \
           "every finished statement is kept and nothing was recorded as a failure. Re-invoke this same line with a higher CAP_USD to resume. ==="
      exit 3
    fi
    if [ "$ROUTE" = claude ] && [ "$rc" -ne 130 ]; then
      wait_s=$("$PY" scripts/is_window_stop.py "$leg_log"); cls=$?
      if [ "$cls" -eq 0 ]; then
        tries=$((tries+1))
        [ "$tries" -ge 48 ] && { note "=== $half : window still spent after $tries waits; stopping ==="; exit 1; }
        : "${wait_s:=900}"
        note "=== $half : usage window spent after $((end-start))s. Waiting ${wait_s}s, then resuming. ==="
        sleep "$wait_s"; continue
      fi
    fi
    note "=== $half : STOPPED after $((end-start))s, exit $rc. Re-invoke this same line to resume. Tail: ==="
    tail -6 "$leg_log" | tee -a "$PROGRESS"
    exit "$rc"
  done
done
if [ -n "$API" ]; then
  note "=== spend on this run: \$$(spent_so_far || echo '?') of the \$$CAP_USD cap (list prices on the responses' own usage) ==="
elif [ "$PAID" = 1 ]; then
  note "=== spend on this run: \$$(awk -v a="$(key_usage)" -v b="$USAGE_START" 'BEGIN{printf "%.4f", a-b}') ==="
fi
note "=== BOTH HALVES DONE ==="
if [ -f "logs/$TAG.reported" ]; then note "=== already reported ($(cat "logs/$TAG.reported")) ==="; exit 0; fi

if [ -n "$SUMMARY_GRAPH" ]; then
  # its own report: the cache checked one to one, the committed record, both judges' tables
  if [ -n "$API" ]; then SG_REPORT=src.summary_graph.report; else SG_REPORT=src.summary_graph_runners.summary_graph_nemotron_report; fi
  "$PY" -m "$SG_REPORT" --benchmark "$SG_BENCH" --tag "run$RUN" --model "$MODEL" \
      --gen-sub "$GEN_SUB" "${judge_flags[@]}" > "logs/$TAG.report.log" 2>&1
  rc=$?
  tail -12 "logs/$TAG.report.log" | tee -a "$PROGRESS"
  if [ "$rc" -ne 0 ]; then note "=== the summary-graph report STOPPED (logs/$TAG.report.log) ==="; exit 6; fi
  stamp > "logs/$TAG.reported"
  note "=== REPORTED (summary graph, both judges) ==="
  exit 0
fi

newest_predictions () {   # the predictions file of a half's newest leg
  local log p posix
  log=$(ls -t logs/"$TAG".$1.leg_*.log 2>/dev/null | head -1)
  [ -n "$log" ] || return 1
  p=$(grep -h "^predictions      :" "$log" | tail -1 | sed 's/^predictions      : //' | tr -d '\r')
  # a leg log written on Windows names it with backslashes, which macOS and Linux read as part of the name
  if [ -n "$p" ] && [ ! -f "$p" ]; then
    posix=$(printf '%s' "$p" | tr '\\' '/')
    if [ -f "$posix" ]; then p=$posix; fi
  fi
  printf '%s\n' "$p"
}
pred_sci=$(newest_predictions scientific); pred_gen=$(newest_predictions general)
if [ -z "$pred_sci" ] || [ -z "$pred_gen" ] || [ ! -f "$pred_sci" ] || [ ! -f "$pred_gen" ]; then
  note "=== could not find both halves' predictions files in the newest leg logs ('$pred_sci', '$pred_gen'); report by hand ==="
  exit 5
fi
note "=== checking the run: $pred_sci + $pred_gen against caches/$CACHE ==="
"$PY" -m src.final_benchmark --check-run "$pred_sci" "$pred_gen" --cache-dir "$CACHE" > "logs/$TAG.check.log" 2>&1
rc=$?
tee -a "$PROGRESS" < "logs/$TAG.check.log"
if [ "$rc" -ne 0 ]; then note "=== the run check FAILED (above): no report written ==="; exit 5; fi
"$PY" -m src.report \
    --items "${ITEMS_STEM}scientific.jsonl" --predictions "$pred_sci" \
    --items "${ITEMS_STEM}general.jsonl" --predictions "$pred_gen" \
    --tables-dir "$TABLES" > "logs/$TAG.report.log" 2>&1
rc=$?
tail -4 "logs/$TAG.report.log" | tee -a "$PROGRESS"
if [ "$rc" -ne 0 ]; then note "=== the report STOPPED (logs/$TAG.report.log) ==="; exit 6; fi
stamp > "logs/$TAG.reported"
note "=== REPORTED: $TABLES (three_class_version/, complete_version/, T9.md) ==="
exit 0
