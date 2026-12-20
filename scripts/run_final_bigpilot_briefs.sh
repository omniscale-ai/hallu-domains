# Condition BRN (the briefs, lenient + list judge) on the big pilot, Sonnet 5.5 on the Claude Code CLI, one run:
# the final grid's "+ Briefs (xhigh)". scripts/run_final_four_briefs.sh is the same pipeline on the full benchmark, and
# scripts/run_final_four_api_briefs.sh (BIGPILOT=1) the same on an API key.
#
#   1. evidence briefs  Sonnet 5.5 effort_xhigh   one per distinct document             (755 on the big pilot)
#   2. claim notes      Sonnet 5.5 effort_high    one per distinct statement + question (810)
#   3. judge            Sonnet 5.5 effort_xhigh   one per statement (970), condition BRN, through
#                       scripts/run_final_benchmark.sh BIGPILOT=1: its own fresh cache, the run check, both versions' tables
#
# SEED_STORE: another run's brief store, only read, e.g. one of the final-benchmark pilot's
#   (results/briefs/briefs_final_pilot_sonnet55_run<N>.jsonl, committed). A brief it holds
#   for one of the big pilot's texts is copied into this run's own store instead of being generated, provided every brief
#   in it was written by claude-sonnet-5-5-cc (or by the same model through another route), evidence at
#   effort_xhigh and claim notes at effort_high, with today's generation prompts: checked before anything starts
#   (python -m src.briefs --check-seed); any other store is refused (stop and ask). Unset: every brief is generated. A seeded brief made no call, so the generation's one-to-one check
#   counts it beside the cache. The queue (scripts/run_final_bigpilot_sonnet55_grid_run1.sh) passes one.
#
# A fresh brief store and a fresh generation cache per run (the store addresses a brief by its text and prompt only, so
#   reusing either hands this run another run's briefs with no error). Both are refused if anything filled them before
#   this run started; the seed is copied in only after that check.
#   store  results/briefs/briefs_final_bigpilot_sonnet55_run${RUN}.jsonl   (gitignored: the briefs_ prefix)
#   cache  caches/cache_run${RUN}_final_bigpilot_sonnet55_briefgen          (the judge's is the final driver's own)
#   logs   logs/final_bigpilot_sonnet55_briefgen_run${RUN}.*  ·  the judge: logs/final_bigpilot_sonnet55_effort_xhigh_briefs_lenient2_run${RUN}.*
#
# TEXT_FROM: the final benchmark's self-contained file (data/final_matched_benchmark/
#   final_matched_benchmark.jsonl), read instead of hydrating the original datasets, by every generation stage
#   (src.generate_briefs --text-from: the texts, and CAP's pictures from that file's folder) and by the judge. Needed on a
#   machine that has only the repository; the queue hands it on when it is given one.
#
# Usage (from the repo root: Git Bash, or a Mac's Terminal with bash <file>; the queue runs it as its last step):
#   RUN=1 SEED_STORE=results/briefs/briefs_final_pilot_sonnet55_run1.jsonl bash scripts/run_final_bigpilot_briefs.sh >> logs/final_bigpilot_sonnet55_briefgen_run1.driver.log 2>&1
#   DRY_RUN=1 RUN=1 bash scripts/run_final_bigpilot_briefs.sh       # names and commands only
#
# Resumable as scripts/run_final_four_briefs.sh is: a finished stage leaves logs/<TAG>.<stage>.done; a spent usage
# window is waited out; the seat is held (SEAT_EXPECTED from the queue; exit 4 on a difference: continuing on another
# seat is a deliberate decision); a stage ending with failed briefs is re-invoked once; any other non-zero exit stops
# it. Every stage runs 5 workers (GEN_WORKERS), the judge the final driver's 5. No runs after 07:00 German time by
# default: run it from the queue, which stops it at 07:00 unless NO_0700_STOP=1, or arm
# scripts/stop_final_four_queue_at.ps1 (it stops these processes too). This driver has no clock of its own.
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
: "${RUN:?set RUN}"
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
SEED_STORE=${SEED_STORE:-}
TEXT_FROM=${TEXT_FROM:-}
MODEL=claude-sonnet-5-5-cc
SLUG=sonnet55
EVIDENCE_SUB=effort_xhigh
CLAIM_SUB=effort_high
JUDGE_SUB=effort_xhigh
JUDGE_LABEL=effort_xhigh_briefs
# brief calls in flight at once (src.generate_briefs --workers); the judge gets the final driver's 5
GEN_WORKERS=${GEN_WORKERS:-5}
TAG=final_bigpilot_${SLUG}_briefgen_run${RUN}
STORE=results/briefs/briefs_final_bigpilot_${SLUG}_run${RUN}.jsonl
GEN_CACHE=cache_run${RUN}_final_bigpilot_${SLUG}_briefgen
# the judge is condition BRN, a lenient + list run, so the final driver appends _lenient2 to its LABEL
JTAG=final_bigpilot_${SLUG}_${JUDGE_LABEL}_lenient2_run${RUN}
JUDGE_CACHE=cache_run${RUN}_final_bigpilot_${SLUG}_${JUDGE_LABEL}_lenient2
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
# (a name starting with '.' is no entry: macOS writes '._<name>' beside a file on exFAT disks and network shares, as
# the final driver's count and check_run also know)
entries () { "$PY" -c "import sys
from src.paths import resolve_cache_dir as r
p = r(sys.argv[1]); print(sum(1 for f in p.rglob('*.json') if not f.name.startswith('.')) if p.is_dir() else 0)" "$1"; }
# distinct briefs (kind, text, prompt), not lines: the store is append-only and a later row for the same address
# wins, so repeated rows must not count as progress. (The path goes in as an argument, never pasted into the source.)
store_lines () { if [ -f "$STORE" ]; then "$PY" -c "import json, sys
print(len({(r['kind'], r['source_sha256'], r['prompt_sha256']) for r in map(json.loads, filter(str.strip, open(sys.argv[1], encoding='utf-8')))}))" "$STORE"; else echo 0; fi; }
# Briefs this run's store holds that the seed store gave it (copied, never generated), counted by address.
# The paths go in as arguments, never pasted into the Python source: a Windows path's backslashes would break it.
seeded_count () { if [ -n "$SEED_STORE" ] && [ -f "$STORE" ]; then "$PY" -c "import json, sys
addr = lambda p: {(r['kind'], r['source_sha256'], r['prompt_sha256']) for r in map(json.loads, filter(str.strip, open(p, encoding='utf-8')))}
print(len(addr(sys.argv[1]) & addr(sys.argv[2])))" "$STORE" "$SEED_STORE"; else echo 0; fi; }

stage_cmd () {   # the generator for one stage (kind:half), as an array in CMD
  local kind=${1%%:*} half=${1##*:} sub
  if [ "$kind" = evidence ]; then sub=$EVIDENCE_SUB; else sub=$CLAIM_SUB; fi
  CMD=("$PY" -u -m src.generate_briefs --items "items/items_final_bigpilot_$half.jsonl" --model "$MODEL"
       --sub "$sub" --kind "$kind" --out "$STORE" --cache-dir "$GEN_CACHE" --workers "$GEN_WORKERS")
  if [ -n "$SEED_STORE" ]; then CMD+=(--seed-store "$SEED_STORE"); fi
  if [ -n "$TEXT_FROM" ]; then CMD+=(--text-from "$TEXT_FROM"); fi
}
# the judge: condition BRN (the lenient + list prompt), the big pilot, the briefs from this store
judge_env=(RUN="$RUN" MODEL="$MODEL" SUB="$JUDGE_SUB" MODEL_SLUG="$SLUG" COND=BRN
           LABEL="$JUDGE_LABEL" EXTRA="--pilot --briefs $STORE" BIGPILOT=1)
if [ -n "$TEXT_FROM" ]; then judge_env+=(TEXT_FROM="$TEXT_FROM"); fi
# the seed store is checked whole before anything starts (in a dry run too)
SEED_LINE=
if [ -n "$SEED_STORE" ]; then
  SEED_LINE=$("$PY" -m src.briefs --check-seed "$SEED_STORE" --model "$MODEL" --evidence-sub "$EVIDENCE_SUB" \
                --claim-sub "$CLAIM_SUB" 2>&1) || { echo "$SEED_LINE"; echo "SEED_STORE does not match this run's settings. Not starting."; exit 2; }
fi

if [ -n "$DRY_RUN" ]; then
  echo "tag $TAG · store $STORE · generation cache caches/$GEN_CACHE · judge cache caches/$JUDGE_CACHE"
  for st in $STAGES; do stage_cmd "$st"; echo "  $st: ${CMD[*]}"; done
  if [ -n "$SEED_LINE" ]; then printf '%s\n' "$SEED_LINE" | sed 's/^/  seed: /'; fi
  echo "  judge: ${judge_env[*]} bash <snapshot of scripts/run_final_benchmark.sh> >> logs/$JTAG.driver.log 2>&1"
  echo "  the judge driver's own dry run:"
  env "${judge_env[@]}" DRY_RUN=1 bash scripts/run_final_benchmark.sh | sed 's/^/    /'
  exit 0
fi

if [ -n "$TEXT_FROM" ] && [ ! -f "$TEXT_FROM" ]; then echo "TEXT_FROM=$TEXT_FROM is not a file. Not starting."; exit 2; fi
echo $$ > "logs/$TAG.pid"
trap 'rm -f "logs/$TAG.pid"' EXIT
# On a Mac: keep it awake while this runs (a Mac that sleeps pauses the run and breaks the calls under way), and let
# the run hold more open files than macOS's default 256. Neither does anything where caffeinate is missing or the
# limit is already higher.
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
SEAT0=${SEAT_EXPECTED:-$(seat)}
if [ -z "$SEAT0" ]; then note "=== could not read the Claude seat; not starting ==="; exit 4; fi
note "=== run $RUN · seat $SEAT0 · store $STORE ($(store_lines) briefs) ==="
if [ -n "$SEED_LINE" ]; then note "=== seed store $SEED_STORE: $(printf '%s' "$SEED_LINE" | tr '\n' ' ') ==="; fi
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

# The fresh-cache check for the generation: one cache entry per brief generated (a seeded brief made no call: counted
# beside it)
n_store=$(store_lines); n_cache=$(entries "$GEN_CACHE"); n_seeded=$(seeded_count)
counts=$("$PY" -c "import json, collections, sys
rows = {(r['kind'], r['source_sha256'], r['prompt_sha256']) for r in map(json.loads, filter(str.strip, open(sys.argv[1], encoding='utf-8')))}
print(dict(collections.Counter(k for k, _, _ in rows)))" "$STORE")
note "=== briefs in the store: $n_store $counts, $n_seeded of them seeded${SEED_STORE:+ from $SEED_STORE} · generation cache caches/$GEN_CACHE: $n_cache entries ==="
if [ "$n_store" != "$((n_cache + n_seeded))" ]; then
  note "=== the generation cache holds $n_cache entries for $((n_store - n_seeded)) generated briefs: not one to one. Not judging. ==="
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
