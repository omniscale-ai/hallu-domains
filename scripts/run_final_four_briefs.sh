# The big pilot's briefs driver is scripts/run_final_bigpilot_briefs.sh.
# Condition BRN (the briefs, lenient + list judge) on the final matched benchmark, Sonnet 5.5, one run: the final
# grid's "+ Briefs (xhigh)" (its last step). scripts/run_final_pilot_briefs.sh is the
# same pipeline on the pilot with the original judge (the pilot's briefs series); this one is the benchmark's.
#
#   1. evidence briefs  Sonnet 5.5 effort_xhigh   one per distinct document          (2,388 on the benchmark)
#   2. claim notes      Sonnet 5.5 effort_high    one per distinct statement + question (3,312)
#   3. judge            Sonnet 5.5 effort_xhigh   one per statement (3,965), condition BRN, through
#                       scripts/run_final_benchmark.sh: its own fresh cache, the run check, both versions' tables
#
# A fresh brief store and a fresh generation cache per run. The store addresses a brief by its text and prompt
#   only (never by the writer or the run), and a generation call's cache key is the same in every run, so reusing
#   either hands this run another run's briefs with no error. Both are refused if anything filled them before this
#   run started.
#   store  results/briefs/briefs_final_four_sonnet55_run${RUN}.jsonl   (gitignored: the briefs_ prefix)
#   cache  caches/cache_run${RUN}_final_four_sonnet55_briefgen          (the judge's is the final driver's own)
#   logs   logs/final_four_sonnet55_briefgen_run${RUN}.*  ·  the judge: logs/final_four_sonnet55_effort_xhigh_briefs_lenient2_run${RUN}.*
#
# Usage (Git Bash, from the repo root; scripts/run_final_four_sonnet55_grid_run1.sh runs it as its last step):
#   RUN=1 bash scripts/run_final_four_briefs.sh >> logs/final_four_sonnet55_briefgen_run1.driver.log 2>&1
#   DRY_RUN=1 RUN=1 bash scripts/run_final_four_briefs.sh       # names and commands only
#
# Resumable: a finished stage leaves logs/<TAG>.<stage>.done and is skipped; finished briefs are in the store and the
# cache, so a resume re-pays for nothing. A spent usage window is waited out (scripts/is_window_stop.py) and the
# stage resumes, unless two waits in a row added no brief. The seat is never changed under a run: the seat at start
# (or SEAT_EXPECTED, from the chain) is checked before every leg, exit 4 on a difference (continuing on another seat
# is a deliberate decision). A stage that ends with failed briefs is re-invoked once (only the missing ones are
# asked); any other non-zero exit stops it.
# The judge runs a snapshot of scripts/run_final_benchmark.sh copied into logs/, so the driver can be edited while
# this runs (bash reads a script as it runs it).
set -u
cd "$(dirname "$0")/.." 2>/dev/null || cd .
: "${RUN:?set RUN}"
PY=${PY:-.venv/Scripts/python.exe}
export PYTHONIOENCODING=utf-8
DRY_RUN=${DRY_RUN:-}
MODEL=claude-sonnet-5-5-cc
# src/final_benchmark.refused_run is asked here, in a DRY_RUN too, before anything is read or written.
REFUSAL=$("$PY" -c "from src.final_benchmark import refused_run; print(refused_run('$MODEL', 'final', '$RUN') or '')") \
  || { echo "could not read src/final_benchmark.refused_run; not starting"; exit 2; }
if [ -n "$REFUSAL" ]; then
  echo "$REFUSAL The big pilot's briefs driver is scripts/run_final_bigpilot_briefs.sh. Not starting."; exit 2
fi
SLUG=sonnet55
EVIDENCE_SUB=effort_xhigh
CLAIM_SUB=effort_high
JUDGE_SUB=effort_xhigh
JUDGE_LABEL=effort_xhigh_briefs
# brief calls in flight at once (src.generate_briefs --workers); the judge gets the final driver's 5
GEN_WORKERS=${GEN_WORKERS:-5}
TAG=final_four_${SLUG}_briefgen_run${RUN}
STORE=results/briefs/briefs_final_four_${SLUG}_run${RUN}.jsonl
GEN_CACHE=cache_run${RUN}_final_four_${SLUG}_briefgen
# the judge is condition BRN, a lenient + list run, so the final driver appends _lenient2 to its LABEL
JTAG=final_four_${SLUG}_${JUDGE_LABEL}_lenient2_run${RUN}
JUDGE_CACHE=cache_run${RUN}_final_four_${SLUG}_${JUDGE_LABEL}_lenient2
STAGES="evidence:scientific claim:scientific evidence:general claim:general"

mkdir -p logs
PROGRESS=logs/$TAG.progress
stamp () { date -u +%Y-%m-%dT%H:%M:%SZ; }
note () { echo "[$(stamp)] $*" | tee -a "$PROGRESS"; }
seat () { claude auth status --json 2>/dev/null | "$PY" -c "import json,sys
try:
    d = json.load(sys.stdin); print(d.get('email', '?'), d.get('subscriptionType', '?'))
except Exception:
    print('')"; }
entries () { "$PY" -c "from src.paths import resolve_cache_dir as r; p=r('$1'); print(sum(1 for _ in p.rglob('*.json')) if p.is_dir() else 0)"; }
# distinct briefs (kind, text, prompt), not lines: the store is append-only and a later row for the same address
# wins, so repeated rows must not count as progress
store_lines () { if [ -f "$STORE" ]; then "$PY" -c "import json
print(len({(r['kind'], r['source_sha256'], r['prompt_sha256']) for r in map(json.loads, filter(str.strip, open('$STORE', encoding='utf-8')))}))"; else echo 0; fi; }

stage_cmd () {   # the generator for one stage (kind:half), as an array in CMD
  local kind=${1%%:*} half=${1##*:} sub
  if [ "$kind" = evidence ]; then sub=$EVIDENCE_SUB; else sub=$CLAIM_SUB; fi
  CMD=("$PY" -u -m src.generate_briefs --items "items/items_bandmatched_four_$half.jsonl" --model "$MODEL"
       --sub "$sub" --kind "$kind" --out "$STORE" --cache-dir "$GEN_CACHE" --workers "$GEN_WORKERS")
}
# the judge: condition BRN (the lenient + list prompt), the benchmark (no PILOT), the briefs from this store
judge_env=(RUN="$RUN" MODEL="$MODEL" SUB="$JUDGE_SUB" MODEL_SLUG="$SLUG" COND=BRN
           LABEL="$JUDGE_LABEL" EXTRA="--pilot --briefs $STORE")

if [ -n "$DRY_RUN" ]; then
  echo "tag $TAG · store $STORE · generation cache caches/$GEN_CACHE · judge cache caches/$JUDGE_CACHE"
  for st in $STAGES; do stage_cmd "$st"; echo "  $st: ${CMD[*]}"; done
  echo "  judge: ${judge_env[*]} bash <snapshot of scripts/run_final_benchmark.sh> >> logs/$JTAG.driver.log 2>&1"
  echo "  the judge driver's own dry run:"
  env "${judge_env[@]}" DRY_RUN=1 bash scripts/run_final_benchmark.sh | sed 's/^/    /'
  exit 0
fi

echo $$ > "logs/$TAG.pid"
trap 'rm -f "logs/$TAG.pid"' EXIT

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
SEAT0=${SEAT_EXPECTED:-$(seat)}
if [ -z "$SEAT0" ]; then note "=== could not read the Claude seat; not starting ==="; exit 4; fi
note "=== run $RUN · seat $SEAT0 · store $STORE ($(store_lines) briefs) ==="
seat_ok () {
  local now
  now=$(seat)
  if [ "$now" != "$SEAT0" ]; then
    note "=== the seat is now '$now', not '$SEAT0'. NOT continuing; re-invoke when the seat is right (or with permission). ==="
    exit 4
  fi
}

for st in $STAGES; do
  done_marker=logs/$TAG.${st/:/_}.done
  if [ -f "$done_marker" ]; then note "=== $st : already DONE ($(cat "$done_marker")), skipping ==="; continue; fi
  stage_cmd "$st"
  waits=0; idle_waits=0; failure_retries=0
  while : ; do
    seat_ok
    before=$(store_lines)
    leg_log=logs/$TAG.${st/:/_}.leg_$(date -u +%Y%m%dT%H%M%SZ).log
    note "=== $st : starting -> $leg_log ($before briefs in the store) ==="
    start=$(date +%s)
    "${CMD[@]}" > "$leg_log" 2>&1
    rc=$?; end=$(date +%s); after=$(store_lines)
    if [ "$rc" -eq 0 ]; then stamp > "$done_marker"; note "=== $st : DONE in $((end-start))s, +$((after-before)) briefs ($after in the store) ==="; break; fi
    if [ "$rc" -ne 130 ]; then
      wait_s=$("$PY" scripts/is_window_stop.py "$leg_log"); cls=$?
      if [ "$cls" -eq 0 ]; then
        waits=$((waits+1))
        if [ "$after" -eq "$before" ]; then idle_waits=$((idle_waits+1)); else idle_waits=0; fi
        [ "$idle_waits" -ge 2 ] && { note "=== $st : two window waits in a row added no brief; stopping ==="; exit 1; }
        [ "$waits" -ge 48 ] && { note "=== $st : window still spent after $waits waits; stopping ==="; exit 1; }
        : "${wait_s:=900}"
        note "=== $st : usage window spent after $((end-start))s (+$((after-before)) briefs). Waiting ${wait_s}s, then resuming. ==="
        sleep "$wait_s"; continue
      fi
      if [ "$rc" -eq 1 ] && grep -q "failure(s); first few" "$leg_log" && ! grep -q "STOPPED EARLY" "$leg_log" \
         && [ "$failure_retries" -lt 1 ]; then
        failure_retries=$((failure_retries+1))
        note "=== $st : ended with failed briefs (+$((after-before)) written); asking only the missing ones again, once ==="
        grep -A6 "failure(s); first few" "$leg_log" | tee -a "$PROGRESS"
        continue
      fi
    fi
    note "=== $st : STOPPED after $((end-start))s, exit $rc. Re-invoke this same line to resume. Tail: ==="
    tail -8 "$leg_log" | tee -a "$PROGRESS"
    exit "$rc"
  done
done

# The fresh-cache check for the generation: one cache entry per brief written, or the cache was shared with something else
n_store=$(store_lines); n_cache=$(entries "$GEN_CACHE")
counts=$("$PY" -c "import json,collections
rows = {(r['kind'], r['source_sha256'], r['prompt_sha256']) for r in map(json.loads, filter(str.strip, open('$STORE', encoding='utf-8')))}
print(dict(collections.Counter(k for k, _, _ in rows)))")
note "=== briefs written: $n_store $counts · generation cache caches/$GEN_CACHE: $n_cache entries ==="
if [ "$n_store" != "$n_cache" ]; then
  note "=== the generation cache holds $n_cache entries for $n_store briefs: not one to one. Not judging. ==="
  exit 5
fi

seat_ok
snap=logs/$JTAG.run_final_benchmark_snapshot.sh
cp scripts/run_final_benchmark.sh "$snap" || { note "=== could not copy the judge driver; not judging ==="; exit 9; }
note "=== judge (cond BRN, $JUDGE_SUB) -> logs/$JTAG.driver.log ==="
env "${judge_env[@]}" bash "$snap" >> "logs/$JTAG.driver.log" 2>&1
rc=$?
tail -3 "logs/$JTAG.progress" 2>/dev/null | tee -a "$PROGRESS"
if [ "$rc" -ne 0 ]; then note "=== the judge stopped, exit $rc (4 = the seat changed). Re-invoke this same line to resume. ==="; exit "$rc"; fi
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
