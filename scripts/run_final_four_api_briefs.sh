# Condition BRN (the briefs, lenient + list judge) on the final matched benchmark through a direct API route (an API key;
# never OpenRouter, never the Claude Code CLI): the final grid's "+ Briefs (xhigh)" for claude-sonnet-5-5-api,
# claude-opus-5-5-api or gpt-6-luna, one run. scripts/run_final_four_briefs.sh is the same pipeline on the Claude
# subscription (seat guard, usage-window waits); this one has neither: a 429 is waited out inside the client, and the
# run is capped in dollars instead.
#
#   1. evidence briefs  the model at effort_xhigh   one per distinct document          (2,388 on the benchmark)
#   2. claim notes      the model at effort_high    one per distinct statement + question (3,312)
#   3. judge            the model at effort_xhigh   one per statement (3,965), condition BRN, through
#                       scripts/run_final_benchmark.sh: its own fresh cache, the run check, both versions' tables
#
# Configure with environment variables:
#   RUN         1, 2, 3 ...                                                                  (required)
#   MODEL       claude-sonnet-5-5-api, claude-opus-5-5-api or gpt-6-luna                      (required)
#   MODEL_SLUG  the model in names: sonnet55api, opus55api, luna. Never a Claude subscription run's slug                (required)
#   CAP_USD     one dollar cap for the whole run, generation and judge, a positive number. Every process gets
#               `--allow-paid --max-usd` with it, and what the generation already billed comes off the judge's share.
#               A spent cap is a clean stop (exit 3): every finished brief and answer is kept; re-invoke with a higher
#               CAP_USD to resume. It is a stop line, not an exact budget: requests already in flight when it is
#               reached finish and bill (up to one call per worker)                          (required)
#   PILOT=1     the final-benchmark pilot (items/items_final_pilot_<half>.jsonl) instead: "final_pilot" in every name
#   BIGPILOT=1  the big pilot (items/items_final_bigpilot_<half>.jsonl) instead: "final_bigpilot" in every name;
#               refused with PILOT=1. GPT-6 Luna's pilot run 1 is refused (PILOT=1 RUN=1: its big-pilot run, cut)
#   SEED_STORE  the big pilot only: another run's brief store, only read. A brief it holds for one of this run's
#               texts is copied into this run's store instead of being generated (src.generate_briefs --seed-store),
#               provided every brief in it was written by MODEL at this driver's efforts with today's prompts: checked
#               before anything starts (python -m src.briefs --check-seed), and any other store is refused (ask first).
#               Unset: every brief is generated. The same model through another route
#               counts as MODEL, so a final-pilot store Sonnet 5.5 wrote through the Claude Code CLI seeds
#               claude-sonnet-5-5-api; the run then mixes two routes at the brief stage, said in the seed check's output,
#               the generation manifest (seeded_from.by_writer), the judge's manifest and its T9.
#   WORKERS     the judge's calls in flight at once (the final driver's own variable; default 50, the API routes' cap)
#   GEN_WORKERS brief calls in flight at once (src.generate_briefs --workers; default WORKERS when set, else 50)
#   TEXT_FROM   the final benchmark's self-contained file, read instead of hydrating the original datasets. The
#               judge always gets it; the generation only if src.generate_briefs has a --text-from (it is looked up in
#               its --help, and a note says so when it has none: the briefs are then generated from the original datasets)
#   DRY_RUN=1   print the names and commands, run nothing
#
# A fresh brief store and a fresh generation cache per run. The store addresses a brief by its text and prompt
#   only (never by the writer or the run), and a generation call's cache key is the same in every run, so reusing
#   either hands this run another run's briefs with no error. Both are refused if anything filled them before this
#   run started.
#   store  results/briefs/briefs_final_four_${MODEL_SLUG}_run${RUN}.jsonl   (gitignored: the briefs_ prefix)
#   cache  caches/cache_run${RUN}_final_four_${MODEL_SLUG}_briefgen         (the judge's is the final driver's own)
#   logs   logs/final_four_${MODEL_SLUG}_briefgen_run${RUN}.*  ·  the judge: logs/final_four_${MODEL_SLUG}_effort_xhigh_briefs_lenient2_run${RUN}.*
#
# Usage (Git Bash, from the repo root; scripts/run_final_four_api_grid.sh runs it as its last step):
#   RUN=1 MODEL=claude-sonnet-5-5-api MODEL_SLUG=sonnet55api CAP_USD=60 \
#     bash scripts/run_final_four_api_briefs.sh >> logs/final_four_sonnet55api_briefgen_run1.driver.log 2>&1
#   DRY_RUN=1 ... the same line                                  # names and commands only
#
# Resumable: a finished stage leaves logs/<TAG>.<stage>.done and is skipped; finished briefs are in the store and the
# cache, so a resume re-pays for nothing. A stage that ends with failed briefs is re-invoked once (only the missing ones
# are asked); any other non-zero exit stops it: re-invoke the same line. What the generation has billed is read from its
# own files when each leg starts (the larger of the manifests' api_usage and the dollars its cache holds), as the final
# driver does for the judge. The judge runs a snapshot of scripts/run_final_benchmark.sh copied into logs/, so the driver
# can be edited while this runs (bash reads a script as it runs it).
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
: "${RUN:?set RUN}" "${MODEL:?set MODEL}" "${MODEL_SLUG:?set MODEL_SLUG}"
# the venv's interpreter: Windows layout first (this repo's), then POSIX, then whatever `python` is (a Mac may
# have only `python3` outside a venv)
if [ -z "${PY:-}" ]; then
  if [ -x .venv/Scripts/python.exe ]; then PY=.venv/Scripts/python.exe
  elif [ -x .venv/bin/python ]; then PY=.venv/bin/python
  elif command -v python >/dev/null 2>&1; then PY=python
  else PY=python3; fi
fi
export PYTHONIOENCODING=utf-8
DRY_RUN=${DRY_RUN:-}
PILOT=${PILOT:-}
BIGPILOT=${BIGPILOT:-}
SEED_STORE=${SEED_STORE:-}
CAP_USD=${CAP_USD:-}
TEXT_FROM=${TEXT_FROM:-}
SLUG=$MODEL_SLUG
if [ -n "$PILOT" ] && [ -n "$BIGPILOT" ]; then
  echo "PILOT=1 and BIGPILOT=1 name two statement sets (the final-benchmark pilot and the big pilot): set one. Not starting."
  exit 2
fi
if [ -n "$SEED_STORE" ] && [ -z "$BIGPILOT" ]; then
  echo "SEED_STORE seeds a run on the big pilot only (BIGPILOT=1). Not starting."; exit 2
fi
# A model may be kept to the big pilot (GPT-6 Luna, and Sonnet 5.5 / Opus 5.5 on the
#   API: src/final_benchmark.refused_run says which and why). Refused here, in a DRY_RUN too, before a brief is planned or
#   written.
if [ -n "$PILOT" ]; then STATEMENT_SET=pilot; elif [ -n "$BIGPILOT" ]; then STATEMENT_SET=bigpilot; else STATEMENT_SET=final; fi
REFUSAL=$("$PY" -c "from src.final_benchmark import refused_run; print(refused_run('$MODEL', '$STATEMENT_SET', '$RUN') or '')") \
  || { echo "could not read src/final_benchmark.refused_run; not starting"; exit 2; }
if [ -n "$REFUSAL" ]; then echo "$REFUSAL Not starting."; exit 2; fi
case "$MODEL" in
  claude-*-api) ROUTE=anthropic ;;
  gpt-*)        ROUTE=openai ;;
  *) echo "$MODEL is not a direct API model (claude-*-api, gpt-*); the Claude subscription's briefs run is" \
          "scripts/run_final_four_briefs.sh. Not starting."; exit 2 ;;
esac
REGISTERED=$("$PY" -c "from src.models import MODELS; s = MODELS.get('$MODEL'); print(s.provider_api if s else '')")
if [ "$REGISTERED" != "$ROUTE" ]; then
  echo "$MODEL is not registered on the $ROUTE API route in src/models.py (it says '${REGISTERED:-not registered}'); not starting"
  exit 2
fi
# a paid run never starts without a cap -- refused in a DRY_RUN too
if [ -z "$CAP_USD" ]; then
  echo "$MODEL is PAID (an API key bills every call): set CAP_USD to the dollar cap for THIS run. Not starting."; exit 2
fi
if ! [[ "$CAP_USD" =~ ^([0-9]+\.?[0-9]*|\.[0-9]+)$ ]] || ! awk -v c="$CAP_USD" 'BEGIN{exit !(c + 0 > 0)}'; then
  echo "CAP_USD='$CAP_USD' is not a positive dollar amount (a plain number such as 60 or 12.50). Not starting."; exit 2
fi
if [ -n "$PILOT" ]; then ITEMS_STEM=items/items_final_pilot_ ; BENCH=final_pilot
elif [ -n "$BIGPILOT" ]; then ITEMS_STEM=items/items_final_bigpilot_ ; BENCH=final_bigpilot
else ITEMS_STEM=items/items_bandmatched_four_ ; BENCH=final_four; fi
EVIDENCE_SUB=effort_xhigh
CLAIM_SUB=effort_high
JUDGE_SUB=effort_xhigh
JUDGE_LABEL=effort_xhigh_briefs
GEN_WORKERS=${GEN_WORKERS:-${WORKERS:-50}}
TAG=${BENCH}_${SLUG}_briefgen_run${RUN}
STORE=results/briefs/briefs_${BENCH}_${SLUG}_run${RUN}.jsonl
GEN_CACHE=cache_run${RUN}_${BENCH}_${SLUG}_briefgen
# the judge is condition BRN, a lenient + list run, so the final driver appends _lenient2 to its LABEL
JTAG=${BENCH}_${SLUG}_${JUDGE_LABEL}_lenient2_run${RUN}
JUDGE_CACHE=cache_run${RUN}_${BENCH}_${SLUG}_${JUDGE_LABEL}_lenient2
STAGES="evidence:scientific claim:scientific evidence:general claim:general"

# Which model owns this tag. A clash is refused before anything is read or written, in a DRY_RUN too: a Claude
#   subscription run's markers (same slug) would make this driver skip a stage or judge that run's briefs.
if [ -f "logs/$TAG.model" ]; then
  owner=$(tr -d '\r\n' < "logs/$TAG.model")
  if [ "$owner" != "$MODEL" ]; then
    echo "logs/$TAG.model says this tag belongs to '$owner', not $MODEL: give this run a MODEL_SLUG of its own. Not starting."; exit 2
  fi
else
  for marker in started evidence_scientific.done claim_scientific.done evidence_general.done claim_general.done; do
    if [ -f "logs/$TAG.$marker" ]; then
      echo "logs/$TAG.$marker exists but logs/$TAG.model does not: this tag was used by a run that is not on an API route" \
           "(the Claude subscription's briefs driver?). Give this run a MODEL_SLUG of its own. Not starting."; exit 2
    fi
  done
fi

mkdir -p logs
PROGRESS=logs/$TAG.progress
stamp () { date -u +%Y-%m-%dT%H:%M:%SZ; }
note () { echo "[$(stamp)] $*" | tee -a "$PROGRESS"; }
# (a name starting with '.' is no entry: macOS writes '._<name>' beside a file on exFAT disks and network shares, as
# check_run and src.api_check also know)
entries () { "$PY" -c "from src.paths import resolve_cache_dir as r; p=r('$1'); print(sum(1 for f in p.rglob('*.json') if not f.name.startswith('.')) if p.is_dir() else 0)"; }
# distinct briefs (kind, text, prompt), not lines: the store is append-only and a later row for the same address
# wins, so repeated rows must not count as progress
store_lines () { if [ -f "$STORE" ]; then "$PY" -c "import json
print(len({(r['kind'], r['source_sha256'], r['prompt_sha256']) for r in map(json.loads, filter(str.strip, open('$STORE', encoding='utf-8')))}))"; else echo 0; fi; }
# What the generation has billed, in dollars: the larger of (a) the fresh dollars in the manifests its leg logs name
# (python -m src.api_limits --spent) and (b) the dollars its own cache holds (every entry in it was a paid call of this
# run, and a killed leg never wrote its manifest's api_usage). $1 = tag whose leg logs name the manifests, $2 = cache dir.
cache_spend_of () { "$PY" -c "import json
from src.paths import resolve_cache_dir as r
p = r('$1'); total = 0.0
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
spent_of () {
  local f m manifests=() from_manifests=0 from_cache
  for f in logs/"$1".*.leg_*.log; do
    [ -f "$f" ] || continue
    while IFS= read -r m; do
      m=$(printf '%s' "$m" | tr -d '\r' | tr '\\' '/')
      [ -f "$m" ] && manifests+=("$m")
    done < <(grep -h "^manifest written BEFORE the first call: " "$f" | sed 's/^manifest written BEFORE the first call: //')
  done
  if [ "${#manifests[@]}" -gt 0 ]; then from_manifests=$("$PY" -m src.api_limits --spent "${manifests[@]}") || return 1; fi
  from_cache=$(cache_spend_of "$2") || return 1
  awk -v a="$from_manifests" -v b="$from_cache" 'BEGIN{printf "%.6f", (a + 0 > b + 0 ? a : b)}'
}

GEN_SPENT=0
# TEXT_FROM for the generation: only if src.generate_briefs has the flag (asked of its --help, once)
GEN_TEXT_FLAGS=()
GEN_TEXT_NOTE=
if [ -n "$TEXT_FROM" ]; then
  if "$PY" -m src.generate_briefs --help 2>/dev/null | grep -q -e "--text-from"; then
    GEN_TEXT_FLAGS=(--text-from "$TEXT_FROM")
  else
    GEN_TEXT_NOTE="src.generate_briefs has no --text-from: the briefs are generated from the original datasets; the judge reads $TEXT_FROM"
  fi
fi
stage_cmd () {   # the generator for one stage (kind:half), as an array in CMD
  local kind=${1%%:*} half=${1##*:} sub
  if [ "$kind" = evidence ]; then sub=$EVIDENCE_SUB; else sub=$CLAIM_SUB; fi
  CMD=("$PY" -u -m src.generate_briefs --items "${ITEMS_STEM}$half.jsonl" --model "$MODEL"
       --sub "$sub" --kind "$kind" --out "$STORE" --cache-dir "$GEN_CACHE" --workers "$GEN_WORKERS"
       --allow-paid --max-usd "$CAP_USD" --spent-usd "$GEN_SPENT")
  if [ "${#GEN_TEXT_FLAGS[@]}" -gt 0 ]; then CMD+=("${GEN_TEXT_FLAGS[@]}"); fi
  if [ -n "$SEED_STORE" ]; then CMD+=(--seed-store "$SEED_STORE"); fi
}
# Briefs this run's store holds that a seed store gave it (copied, never generated), counted by address.
# The paths go in as arguments, never pasted into the Python source: a Windows path's backslashes would break it.
seeded_count () { if [ -n "$SEED_STORE" ] && [ -f "$STORE" ]; then "$PY" -c "import json, sys
addr = lambda p: {(r['kind'], r['source_sha256'], r['prompt_sha256']) for r in map(json.loads, filter(str.strip, open(p, encoding='utf-8')))}
print(len(addr(sys.argv[1]) & addr(sys.argv[2])))" "$STORE" "$SEED_STORE"; else echo 0; fi; }
# A seed store is checked whole before anything starts: every brief written by MODEL at these efforts with
#   today's prompts, or nothing is seeded and nothing starts (stop and ask)
SEED_LINE=
if [ -n "$SEED_STORE" ]; then
  SEED_LINE=$("$PY" -m src.briefs --check-seed "$SEED_STORE" --model "$MODEL" --evidence-sub "$EVIDENCE_SUB" \
                --claim-sub "$CLAIM_SUB" 2>&1) || { echo "$SEED_LINE"; echo "SEED_STORE does not match this run's settings. Not starting."; exit 2; }
fi
# the judge: condition BRN (the lenient + list prompt), the briefs from this store, what is left of the cap
judge_env_for () {   # $1 = the judge's share of the cap, in dollars; sets JUDGE_ENV, the arguments of `env`
  # the leading `-u NAME` clear whatever the caller's shell exported that would reach the judge's run (a stray
  # SKIP_ITEMS or ITEM_IDS_FROM_* would silently restrict it); everything the judge needs is set explicitly
  JUDGE_ENV=(-u ORIGINAL_PROMPT -u SUMMARY_GRAPH -u JUDGES -u SKIP_ITEMS -u ITEM_IDS_FROM_scientific
             -u ITEM_IDS_FROM_general -u DETECTOR -u GEN_SUB -u DRY_RUN -u PILOT
             RUN="$RUN" MODEL="$MODEL" SUB="$JUDGE_SUB" MODEL_SLUG="$SLUG" COND=BRN LABEL="$JUDGE_LABEL"
             EXTRA="--pilot --briefs $STORE" CAP_USD="$1")
  if [ -n "$PILOT" ]; then JUDGE_ENV+=(PILOT=1); fi
  if [ -n "$BIGPILOT" ]; then JUDGE_ENV+=(BIGPILOT=1); fi
}
judge_share () { awk -v c="$CAP_USD" -v s="$1" 'BEGIN{printf "%.6f", c - s}'; }   # the cap less the generation's spend

if [ -n "$DRY_RUN" ]; then
  GEN_SPENT=$(spent_of "$TAG" "$GEN_CACHE") || { echo "could not read the generation's spend so far; not starting"; exit 1; }
  echo "tag $TAG · store $STORE · generation cache caches/$GEN_CACHE · judge cache caches/$JUDGE_CACHE" \
       "· route $ROUTE · cap \$$CAP_USD (generation spent so far \$$GEN_SPENT)"
  for st in $STAGES; do stage_cmd "$st"; echo "  $st: ${CMD[*]}"; done
  echo "  (--spent-usd is read again from the generation's manifests and cache when each leg starts)"
  if [ -n "$GEN_TEXT_NOTE" ]; then echo "  note: $GEN_TEXT_NOTE"; fi
  if [ -n "$SEED_LINE" ]; then printf '%s\n' "$SEED_LINE" | sed 's/^/  seed: /'; fi
  share=$(judge_share "$GEN_SPENT")
  if awk -v s="$share" 'BEGIN{exit !(s + 0 <= 0)}'; then
    echo "  the generation has already spent the whole cap: no share is left for the judge"
    exit 0
  fi
  judge_env_for "$share"
  echo "  judge: ${JUDGE_ENV[*]} bash <snapshot of scripts/run_final_benchmark.sh> >> logs/$JTAG.driver.log 2>&1"
  echo "  the judge driver's own dry run:"
  env "${JUDGE_ENV[@]}" DRY_RUN=1 bash scripts/run_final_benchmark.sh | sed 's/^/    /'
  exit 0
fi

if [ -n "$TEXT_FROM" ] && [ ! -f "$TEXT_FROM" ]; then echo "TEXT_FROM=$TEXT_FROM is not a file. Not starting."; exit 2; fi
echo "$MODEL" > "logs/$TAG.model"
echo $$ > "logs/$TAG.pid"
trap 'rm -f "logs/$TAG.pid"' EXIT
# On a Mac: keep it awake while this runs (a Mac that sleeps pauses the run and breaks the calls under way), and let
# the generation hold more open files than macOS's default 256 (up to 50 calls in flight, each on its own
# connection). Neither does anything where caffeinate is missing or the limit is already higher.
if command -v caffeinate >/dev/null 2>&1; then caffeinate -is -w $$ >/dev/null 2>&1 & fi
nofile=$(ulimit -S -n 2>/dev/null)
if [ "$nofile" != unlimited ] && [ "$nofile" -lt 4096 ] 2>/dev/null; then ulimit -S -n 4096 2>/dev/null; fi

# Fresh store and caches on the first launch; afterwards they are this run's own.
if [ ! -f "logs/$TAG.started" ]; then
  if [ "$(store_lines)" != 0 ]; then note "=== $STORE already holds briefs and this run never started. Not starting. ==="; exit 2; fi
  for c in "$GEN_CACHE" "$JUDGE_CACHE"; do
    n=$(entries "$c")
    if [ "$n" != 0 ]; then note "=== caches/$c already holds $n answers and this run never started. Not starting. ==="; exit 2; fi
  done
  if [ -f "logs/$JTAG.started" ]; then note "=== the judge run $JTAG has already started. Not starting. ==="; exit 2; fi
  stamp > "logs/$TAG.started"
fi
# the judge driver names the judge's files itself: they must be the ones this driver checks afterwards
judge_env_for "$CAP_USD"
judge_dry=$(env "${JUDGE_ENV[@]}" DRY_RUN=1 bash scripts/run_final_benchmark.sh) \
  || { note "=== the judge driver refused its own dry run ($judge_dry). Not starting. ==="; exit 9; }
named=$(echo "$judge_dry" | head -1 | awk '{print $2}')
if [ "$named" != "$JTAG" ]; then
  note "=== the judge driver would name its run '$named', not '$JTAG': the names disagree. Not starting. ==="; exit 9
fi
note "=== run $RUN · $MODEL on the $ROUTE API · cap \$$CAP_USD · store $STORE ($(store_lines) briefs) ==="
if [ -n "$GEN_TEXT_NOTE" ]; then note "=== $GEN_TEXT_NOTE ==="; fi
if [ -n "$SEED_LINE" ]; then note "=== seed store $SEED_STORE: $(printf '%s' "$SEED_LINE" | tr '\n' ' ') ==="; fi

for st in $STAGES; do
  done_marker=logs/$TAG.${st/:/_}.done
  if [ -f "$done_marker" ]; then note "=== $st : already DONE ($(cat "$done_marker")), skipping ==="; continue; fi
  failure_retries=0
  while : ; do
    before=$(store_lines)
    GEN_SPENT=$(spent_of "$TAG" "$GEN_CACHE") || { note "=== could not read the generation's spend so far; not starting $st ==="; exit 1; }
    if awk -v s="$GEN_SPENT" -v c="$CAP_USD" 'BEGIN{exit !(s + 0 >= c + 0)}'; then
      note "=== SPEND CAP: \$$GEN_SPENT of the \$$CAP_USD cap is already spent. $st NOT started." \
           "Re-invoke this same line with a higher CAP_USD to continue. ==="
      exit 3
    fi
    stage_cmd "$st"
    leg_log=logs/$TAG.${st/:/_}.leg_$(date -u +%Y%m%dT%H%M%SZ).log
    note "=== $st : starting -> $leg_log ($before briefs in the store, \$$GEN_SPENT of the \$$CAP_USD cap spent) ==="
    start=$(date +%s)
    "${CMD[@]}" > "$leg_log" 2>&1
    rc=$?; end=$(date +%s); after=$(store_lines)
    if [ "$rc" -eq 0 ]; then stamp > "$done_marker"; note "=== $st : DONE in $((end-start))s, +$((after-before)) briefs ($after in the store) ==="; break; fi
    # (the run's own cap only: the account's spend limit and its organisation's monthly cap say so in other words, and
    # a higher CAP_USD cannot lift them, so they end below as an ordinary stop)
    if grep -qE "the run's spend cap is reached|STOPPED AT THE SPEND CAP|SpendCapReached" "$leg_log"; then
      spent_now=$(spent_of "$TAG" "$GEN_CACHE") || spent_now="?"
      note "=== $st : SPEND CAP reached after $((end-start))s (+$((after-before)) briefs, \$$spent_now of the \$$CAP_USD cap)." \
           "A clean stop: every finished brief is kept. Re-invoke this same line with a higher CAP_USD to resume. ==="
      exit 3
    fi
    if [ "$rc" -eq 1 ] && grep -q "failure(s); first few" "$leg_log" && ! grep -q "STOPPED EARLY" "$leg_log" \
       && [ "$failure_retries" -lt 1 ]; then
      failure_retries=$((failure_retries+1))
      note "=== $st : ended with failed briefs (+$((after-before)) written); asking only the missing ones again, once ==="
      grep -A6 "failure(s); first few" "$leg_log" | tee -a "$PROGRESS"
      continue
    fi
    note "=== $st : STOPPED after $((end-start))s, exit $rc. Re-invoke this same line to resume. Tail: ==="
    tail -8 "$leg_log" | tee -a "$PROGRESS"
    exit "$rc"
  done
done

# The fresh-cache check for the generation: one cache entry per brief written, or the cache was shared with something
# else (a brief copied from SEED_STORE made no call, so it is counted beside the cache, never in it)
n_store=$(store_lines); n_cache=$(entries "$GEN_CACHE"); n_seeded=$(seeded_count)
counts=$("$PY" -c "import json,collections
rows = {(r['kind'], r['source_sha256'], r['prompt_sha256']) for r in map(json.loads, filter(str.strip, open('$STORE', encoding='utf-8')))}
print(dict(collections.Counter(k for k, _, _ in rows)))")
if [ -n "$SEED_STORE" ]; then
  note "=== briefs in the store: $n_store $counts, $n_seeded of them seeded from $SEED_STORE · generation cache caches/$GEN_CACHE: $n_cache entries ==="
  if [ "$n_store" != "$((n_cache + n_seeded))" ]; then
    note "=== the generation cache holds $n_cache entries for $((n_store - n_seeded)) generated briefs: not one to one. Not judging. ==="
    exit 5
  fi
else
  note "=== briefs written: $n_store $counts · generation cache caches/$GEN_CACHE: $n_cache entries ==="
  if [ "$n_store" != "$n_cache" ]; then
    note "=== the generation cache holds $n_cache entries for $n_store briefs: not one to one. Not judging. ==="
    exit 5
  fi
fi

# the judge's share of the cap is what the generation left; the judge driver enforces it exactly as it does for any run
GEN_SPENT=$(spent_of "$TAG" "$GEN_CACHE") || { note "=== could not read the generation's spend; not judging ==="; exit 1; }
share=$(judge_share "$GEN_SPENT")
if awk -v s="$share" 'BEGIN{exit !(s + 0 <= 0)}'; then
  note "=== SPEND CAP: the generation spent \$$GEN_SPENT of the \$$CAP_USD cap; nothing is left for the judge." \
       "Re-invoke this same line with a higher CAP_USD to continue. ==="
  exit 3
fi
note "=== the generation billed \$$GEN_SPENT; the judge gets the rest of the \$$CAP_USD cap: \$$share ==="
judge_env_for "$share"
snap=logs/$JTAG.run_final_benchmark_snapshot.sh
cp scripts/run_final_benchmark.sh "$snap" || { note "=== could not copy the judge driver; not judging ==="; exit 9; }
note "=== judge (cond BRN, $JUDGE_SUB) -> logs/$JTAG.driver.log ==="
env "${JUDGE_ENV[@]}" bash "$snap" >> "logs/$JTAG.driver.log" 2>&1
rc=$?
tail -3 "logs/$JTAG.progress" 2>/dev/null | tee -a "$PROGRESS"
if [ "$rc" -eq 3 ]; then
  note "=== the judge stopped on the spend cap (exit 3). A clean stop: re-invoke this same line with a higher CAP_USD to resume. ==="; exit 3
fi
if [ "$rc" -ne 0 ]; then note "=== the judge stopped, exit $rc. Re-invoke this same line to resume. ==="; exit "$rc"; fi
# The fresh-cache check for the judge: the run check skips the one-to-one count on the briefs (generation may share a cache
# elsewhere); here the briefs have their own cache, so the judge's must hold one entry per answered statement.
line=$(grep "answered statements" "logs/$JTAG.check.log" | tail -1)
n_judge=$(echo "$line" | sed -n 's/.*: \([0-9,]*\) entries;.*/\1/p' | tr -d ,)
n_answered=$(echo "$line" | sed -n 's/.*statements (a cached call each): \([0-9,]*\).*/\1/p' | tr -d ,)
if [ -z "$n_judge" ] || [ "$n_judge" != "$n_answered" ]; then
  note "=== the judge cache is not one to one ('$line') ==="; exit 5
fi
note "=== RUN $RUN DONE: judge cache one to one ($n_judge = $n_answered) ==="
exit 0
