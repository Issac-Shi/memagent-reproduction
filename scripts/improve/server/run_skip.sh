#!/usr/bin/env bash
# Chunk skipping and multi-head memory on the GPU server, with our reading loop (improvements/ruler_hqa.py
# --api recurrent-improved).
#
#   bash run_skip.sh smoke   Group A, the first 16 questions of eval_200: full read, then question + memory at 50%
#                            skip. Runs in the foreground (a few minutes) and checks the outputs.
#   bash run_skip.sh full    Groups A and B at 28K and 56K (eval_200, eval_400): a traced full-read baseline, then
#                            question-only and question + memory skipping at 30%, 50% and 70%. Needs a passed smoke
#                            run, and a passed val run for multi-head configurations. Pre-check in the foreground,
#                            then continues in the background. Progress: tail -n 30 <run dir>/logs/run.log
#   bash run_skip.sh val     Multi-head format check on the validation set (ROOT/hotpotqa_val, disjoint from the test
#                            questions): groups A and B, the first N_VAL (16) questions at 56K and 28K, configurations
#                            h4 and q30h4. Passes when check_run.py --criteria passes; then multi-head full runs may
#                            start. Pre-check in the foreground, then continues in the background.
#
# Configuration names: full; q<rate> (question-only query) or qm<rate> (question + memory) with a two-digit skip
# rate in percent; then optionally h<heads> (multi-head memory) and t<tokens> (max_tokens of each memory update),
# e.g. h4 (full read, 4 heads), q30h4, h4t256. Any other name fails the pre-check.
# Environment options: RUN_ID (name of the run directory), DRY_RUN=1 (print the plan only), AUTO_SHUTDOWN=1 with
# SHUTDOWN_DELAY_MIN (shut the machine down that many minutes after the run), RUN_GROUPS / LENS / CONFIGS to run a
# subset (e.g. to re-run one configuration), FOREGROUND=1 (full and val: stay in the foreground and return the
# checks' exit code), PROBE=1 (after a server starts and before any evaluation: fixed-prompt greedy probe,
# probe_logprobs.py, compared byte for byte with PROBE_DIR/probe_<group>.json; a group without a reference records
# one; a group whose probe differs is not run).
# Expected layout: ROOT/improvements = improvements/*.py of our repository, ROOT/scripts/improve = this directory,
# the models, data, Python environment and MemAgent checkout of the reproduction (nothing else is installed).
# Output: ROOT/improve_results/<RUN_ID>/{ruler_hqa_<L>/, logs/, summary.txt, env_info.json}.
set -u
MODE=${1:-}
case "$MODE" in smoke|full|val) ;; *) echo "Usage: bash $0 <smoke|full|val>"; exit 2 ;; esac

ROOT=${ROOT:-/root/autodl-tmp}
M=$ROOT/models
EVAL_DIR=$ROOT/MemAgent/taskutils/memory_eval
IMP=$ROOT/improvements
HERE=$(cd "$(dirname "$(readlink -f "$0")")" && pwd)
SELF=$HERE/$(basename "$0")
PORT=8000
MAX_TRIES=3                  # a configuration with missing questions is re-run (without --force) up to 3 times
AUTO_SHUTDOWN=${AUTO_SHUTDOWN:-0}
SHUTDOWN_DELAY_MIN=${SHUTDOWN_DELAY_MIN:-1}   # with AUTO_SHUTDOWN=1: minutes to wait after the run (time to download)
DRY_RUN=${DRY_RUN:-0}
SHUTDOWN_CMD=${SHUTDOWN_CMD:-/usr/bin/shutdown}
FOREGROUND=${FOREGROUND:-0}
PROBE=${PROBE:-0}
PROBE_DIR=${PROBE_DIR:-$ROOT/improve_results/probe_ref}   # prompts.json, probe_<group>.json
VAL_SRC=$ROOT/hotpotqa_val

if [ "$MODE" = smoke ]; then
  RUN_ID=${RUN_ID:-$(date +%F)_A_skip-smoke}
  RUN_GROUPS=${RUN_GROUPS:-A} LENS=${LENS:-200} CONFIGS=${CONFIGS:-full qm50} N_EXPECT=16
elif [ "$MODE" = val ]; then
  RUN_ID=${RUN_ID:-$(date +%F)_AB_mhm-val}
  RUN_GROUPS=${RUN_GROUPS:-A B} LENS=${LENS:-400 200} CONFIGS=${CONFIGS:-h4 q30h4} N_EXPECT=${N_VAL:-16}
else
  RUN_ID=${RUN_ID:-$(date +%F)_AB_skip}
  RUN_GROUPS=${RUN_GROUPS:-A B} LENS=${LENS:-200 400} CONFIGS=${CONFIGS:-full q30 qm30 q50 qm50 q70 qm70}
  N_EXPECT=128
fi
OUT=$ROOT/improve_results/$RUN_ID
LOG=$OUT/logs
SMOKE_OK=$ROOT/improve_results/.smoke_ok
VAL_OK=$ROOT/improve_results/.val_ok

export PATH=/root/miniconda3/bin:$PATH
export VLLM_USE_V1=0         # as in the reproduction: the V1 engine does not fit on a 24 GB GPU with default settings
unset http_proxy https_proxy HTTP_PROXY HTTPS_PROXY all_proxy ALL_PROXY MAX_INPUT_LEN MAX_OUTPUT_LEN
export no_proxy=127.0.0.1,localhost NO_PROXY=127.0.0.1,localhost
export SERVE_HOST=127.0.0.1 SERVE_PORT=$PORT
export RECURRENT_CHUNK_SIZE=5000 RECURRENT_MAX_NEW=1024 RECURRENT_MAX_CONTEXT_LEN=100000000000
if [ "$MODE" = full ]; then export DATAROOT=$ROOT/hotpotqa; else export DATAROOT=$OUT/data; fi

model_dir()   { case $1 in A) echo "$M/RL-MemoryAgent-7B" ;; B) echo "$M/Qwen2.5-7B-Instruct" ;; esac; }
served_name() { case $1 in A) echo "BytedTsinghua-SIA/RL-MemoryAgent-7B" ;; B) echo "Qwen/Qwen2.5-7B-Instruct" ;; esac; }
file_prefix() { case $1 in A) echo "MemoryAgent-7B" ;; B) echo "Qwen-7B" ;; esac; }
config_args() {              # full: no options; q50: question only, 50% skip; qm30: question + memory, 30% skip;
                             # h4: 4 memory heads; t256: max_tokens 256 per memory update (see the names above).
                             # Returns 1 (and prints nothing) for any other name.
  local re='^(full|(qm|q)([0-9]{2}))?(h([1-9][0-9]?)(t([1-9][0-9]*))?)?$' out=""
  [[ -n $1 && $1 =~ $re ]] || return 1
  local base=${BASH_REMATCH[1]} q=${BASH_REMATCH[2]} rate=${BASH_REMATCH[3]} heads=${BASH_REMATCH[5]}
  local tok=${BASH_REMATCH[7]}
  if [ "$base" = full ] && [ -n "$heads" ]; then return 1; fi
  if [ -n "$q" ]; then
    if [ "$((10#$rate))" -lt 1 ] || [ "$((10#$rate))" -gt 95 ]; then return 1; fi
    out="--skip_query $q --skip_rate 0.$rate"
  fi
  if [ -n "$heads" ]; then
    if [ "$heads" -lt 2 ] || [ "$heads" -gt 16 ]; then return 1; fi
    out="${out:+$out }--heads $heads"
    if [ -n "$tok" ]; then
      if [ "$tok" -lt 64 ] || [ "$tok" -gt 4096 ]; then return 1; fi
      out="$out --head_tokens $tok"
    fi
  fi
  echo "$out"
}
is_multihead() { [[ $1 =~ h[1-9] ]]; }
loop_sha()     { sha256sum "$IMP/recurrent_improved.py" | cut -d' ' -f1; }   # a passed val run is valid for this loop
eval_cmd() {                 # eval_cmd <group> <length> <config>
  echo "python $IMP/ruler_hqa.py --model $(served_name "$1") --tokenizer $(model_dir "$1") --api recurrent-improved" \
       "--length $2 --save_dir $OUT/ruler_hqa_$2 --save_file $(file_prefix "$1")-$3 --n_proc 256 $(config_args "$3")"
}

for c in $CONFIGS; do
  config_args "$c" > /dev/null || { echo "✗ unknown configuration name: $c"; exit 2; }
done

if [ "$DRY_RUN" = 1 ]; then
  echo "Run directory: $OUT (DATAROOT=$DATAROOT, $N_EXPECT questions per configuration)"
  for g in $RUN_GROUPS; do
    echo "Group $g: vllm serve $(model_dir "$g") --served-model-name $(served_name "$g") --port $PORT"
    for L in $LENS; do for c in $CONFIGS; do echo "  $(eval_cmd "$g" "$L" "$c")"; done; done
  done
  exit 0
fi

mkdir -p "$LOG"
say()      { echo "[$(date '+%m-%d %H:%M:%S')] $*" | tee -a "$LOG/run.log"; }
nlines()   { if [ -f "$1" ]; then wc -l < "$1" | tr -d ' '; else echo 0; fi; }
gpu_used() { nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits | head -1 | tr -d ' '; }
ready()    { curl -s --noproxy '*' "http://127.0.0.1:$PORT/v1/models" | grep -qF "\"$1\""; }

# ---------------- Pre-check (foreground) ----------------
precheck() {
  local ok=1 f g L
  if [ -f "$LOG/run.pid" ] && kill -0 "$(cat "$LOG/run.pid")" 2>/dev/null; then
    echo "✗ this run is already going in the background (PID $(cat "$LOG/run.pid"))"
    return 1
  fi
  [ "$MODE" != full ] || [ -f "$SMOKE_OK" ] || { echo "✗ run 'bash $0 smoke' first"; ok=0; }
  if [ "$MODE" = full ]; then
    for c in $CONFIGS; do
      if is_multihead "$c" && [ "$(cat "$VAL_OK" 2>/dev/null)" != "$(loop_sha)" ]; then
        echo "✗ run 'bash $0 val' first with this recurrent_improved.py (multi-head: $c)"; ok=0; break
      fi
    done
  fi
  for f in "$IMP/ruler_hqa.py" "$IMP/recurrent_improved.py" "$IMP/chunk_scoring.py" "$EVAL_DIR/utils/recurrent.py" \
           "$HERE/check_run.py" "$HERE/env_info.py"; do
    [ -f "$f" ] || { echo "✗ missing $f"; ok=0; }
  done
  if [ "$PROBE" = 1 ]; then
    [ -f "$HERE/probe_logprobs.py" ] || { echo "✗ missing $HERE/probe_logprobs.py"; ok=0; }
    [ -f "$PROBE_DIR/prompts.json" ] || { echo "✗ missing $PROBE_DIR/prompts.json"; ok=0; }
    case " $RUN_GROUPS " in *" B "*)
      [ -f "$PROBE_DIR/probe_B.json" ] || { echo "✗ missing $PROBE_DIR/probe_B.json (group B reference)"; ok=0; } ;;
    esac
  fi
  for g in $RUN_GROUPS; do
    [ -f "$(model_dir "$g")/config.json" ] || { echo "✗ missing model $(model_dir "$g")"; ok=0; }
  done
  local src=$ROOT/hotpotqa
  [ "$MODE" = val ] && src=$VAL_SRC
  for L in $LENS; do
    [ -f "$src/eval_$L.json" ] || { echo "✗ missing $src/eval_$L.json"; ok=0; }
  done
  command -v vllm > /dev/null || { echo "✗ vllm command not found"; ok=0; }
  [ "$(python -c 'import vllm; print(vllm.__version__)' 2>/dev/null | tail -1)" = 0.8.2 ] \
    || { echo "✗ vllm is not 0.8.2"; ok=0; }
  python -c 'import sys; sys.path.insert(0, sys.argv[1]); from porter_stemmer import PorterStemmer as P
words = ["portrayed", "government", "served", "universities", "nationality", "composers"]
assert [P().stem(w) for w in words] == ["portray", "govern", "serv", "univers", "nation", "compos"]' "$IMP" 2>/dev/null \
    || { echo "✗ the Porter stemmer in $IMP does not work as expected"; ok=0; }
  [ "$(df -Pk "$ROOT" | awk 'NR==2 {print $4}')" -ge $((5 * 1024 * 1024)) ] || { echo "✗ less than 5 GB free on $ROOT"; ok=0; }
  if ! gpu_used > /dev/null 2>&1; then
    echo "✗ no GPU visible"; ok=0
  elif [ "$(gpu_used)" -ge 1500 ]; then
    echo "… GPU memory in use; stopping leftover vllm servers"
    pkill -f "vllm serve"
    for _ in $(seq 45); do [ "$(gpu_used)" -lt 1500 ] && break; sleep 2; done
    [ "$(gpu_used)" -lt 1500 ] || { echo "✗ GPU memory still in use: $(gpu_used) MiB"; ok=0; }
  fi
  [ $ok = 1 ]
}

if [ "${_RUN_SKIP_BG:-0}" != 1 ]; then
  if ! precheck; then echo "Pre-check failed; nothing was started."; exit 1; fi
  if [ "$MODE" = smoke ]; then
    mkdir -p "$DATAROOT"
    python -c 'import json, sys; json.dump(json.load(open(sys.argv[1]))[:16], open(sys.argv[2], "w"))' \
      "$ROOT/hotpotqa/eval_200.json" "$DATAROOT/eval_200.json" || exit 1
  else
    if [ "$MODE" = val ]; then
      mkdir -p "$DATAROOT"
      for L in $LENS; do
        python -c 'import json, sys; d = json.load(open(sys.argv[1], encoding="utf-8"))[:int(sys.argv[3])]
json.dump(d, open(sys.argv[2], "w", encoding="utf-8"))' "$VAL_SRC/eval_$L.json" "$DATAROOT/eval_$L.json" "$N_EXPECT" \
          || exit 1
      done
    fi
    if [ "$FOREGROUND" = 1 ]; then
      echo $$ > "$LOG/run.pid"
      echo "✓ Pre-check passed; running in the foreground (PID $$). Progress: tail -n 30 $LOG/run.log"
    else
      _RUN_SKIP_BG=1 RUN_ID=$RUN_ID RUN_GROUPS=$RUN_GROUPS LENS=$LENS CONFIGS=$CONFIGS N_VAL=$N_EXPECT \
        AUTO_SHUTDOWN=$AUTO_SHUTDOWN SHUTDOWN_DELAY_MIN=$SHUTDOWN_DELAY_MIN PROBE=$PROBE PROBE_DIR=$PROBE_DIR \
        nohup bash "$SELF" "$MODE" >> "$LOG/run.out" 2>&1 &
      echo $! > "$LOG/run.pid"
      echo "✓ Pre-check passed; running in the background (PID $!)."
      echo "  Progress: tail -n 30 $LOG/run.log"
      echo "  To stop: kill $! ; pkill -f 'vllm serve'"
      exit 0
    fi
  fi
fi

# ---------------- Runs ----------------
SPID=""
CUR=()

stop_server() {
  if [ -n "$SPID" ]; then
    kill -TERM -- "-$SPID" 2>/dev/null
    for _ in $(seq 60); do kill -0 "$SPID" 2>/dev/null || break; sleep 2; done
    kill -KILL -- "-$SPID" 2>/dev/null
    SPID=""
  fi
  pkill -f "vllm serve" 2>/dev/null
  for _ in $(seq 90); do [ "$(gpu_used)" -lt 1500 ] && return 0; sleep 2; done
  pkill -9 -f "vllm serve" 2>/dev/null
  sleep 10
  say "Warning: GPU memory still in use after stopping the server: $(gpu_used) MiB"
}

start_server_once() {        # start_server_once <group>
  local g=$1
  say "Starting group $g server: $(served_name "$g")"
  cd "$ROOT" || return 1
  setsid nohup vllm serve "$(model_dir "$g")" --served-model-name "$(served_name "$g")" --port "$PORT" \
    >> "$LOG/serve_$g.log" 2>&1 < /dev/null &
  SPID=$!
  for _ in $(seq 180); do    # up to 30 minutes
    if ! kill -0 "$SPID" 2>/dev/null; then
      say "Group $g server failed to start; see the end of $LOG/serve_$g.log"
      SPID=""
      return 1
    fi
    if ready "$(served_name "$g")"; then say "Group $g server ready"; return 0; fi
    sleep 10
  done
  say "Group $g server not ready after 30 minutes"
  stop_server
  return 1
}

start_server() {             # one retry
  start_server_once "$1" && return 0
  stop_server
  sleep 20
  start_server_once "$1"
}

probe_gate() {               # probe_gate <group>: fixed-prompt greedy probe on the idle server, before any evaluation
  local g=$1 ref="$PROBE_DIR/probe_$1.json" out
  out="$OUT/probe_${g}_$(date +%m%d-%H%M%S).json"
  say "Group $g probe: 16 fixed prompts, greedy, one at a time"
  if ! python "$HERE/probe_logprobs.py" probe "$PROBE_DIR/prompts.json" "$out" "$(served_name "$g")" "$PORT" \
      >> "$LOG/probe.log" 2>&1; then
    say "Group $g probe failed to run; see $LOG/probe.log"
    return 1
  fi
  if [ ! -f "$ref" ]; then
    cp "$out" "$ref"
    say "Group $g probe recorded as the reference: $ref"
    return 0
  fi
  if cmp -s "$out" "$ref"; then say "Group $g probe identical to the reference"; return 0; fi
  python "$HERE/probe_logprobs.py" compare "$ref" "$out" >> "$LOG/probe.log" 2>&1
  say "Group $g probe DIFFERS from the reference $ref; see $LOG/probe.log"
  return 1
}

ensure_server() {            # restart the current server once if it stopped responding
  ready "$(served_name "${CUR[0]}")" && return 0
  say "Group ${CUR[0]} server not responding; restarting"
  stop_server
  start_server "${CUR[0]}"
}

run_config() {               # run_config <group> <length> <config>
  local g=$1 L=$2 c=$3 try before t0
  local save
  save="$(file_prefix "$g")-$c"
  local f="$OUT/ruler_hqa_$L/$save.jsonl"
  for try in $(seq "$MAX_TRIES"); do
    [ "$(nlines "$f")" -ge "$N_EXPECT" ] && break
    ensure_server || return 1
    before=$(nlines "$f")
    t0=$(date +%s)
    say "Group $g eval_$L $c: attempt $try ($before results so far)"
    # shellcheck disable=SC2046
    ( cd "$EVAL_DIR" && time python "$IMP/ruler_hqa.py" --model "$(served_name "$g")" --tokenizer "$(model_dir "$g")" \
        --api recurrent-improved --length "$L" --save_dir "$OUT/ruler_hqa_$L" --save_file "$save" --n_proc 256 \
        $(config_args "$c") ) >> "$LOG/${g}_${L}_$c.log" 2>&1
    printf '%s\t%s\t%s\t%s\t%s\t%s\t%s\n' "$save" "$L" "$try" "$t0" "$(date +%s)" "$before" "$(nlines "$f")" \
      >> "$LOG/timing.tsv"
  done
  say "Group $g eval_$L $c done: $(nlines "$f")/$N_EXPECT results"
}

say "===== Start $MODE run $RUN_ID: groups $RUN_GROUPS, lengths $LENS, configurations $CONFIGS ====="
python "$HERE/env_info.py" "$OUT/env_info.json" "$IMP" "$ROOT/MemAgent" > /dev/null 2>> "$LOG/run.log"
stop_server
for g in $RUN_GROUPS; do
  CUR=("$g")
  if start_server "$g"; then
    if [ "$PROBE" = 1 ] && ! probe_gate "$g"; then
      say "Group $g: probe gate failed; skipping group $g"
    else
      for L in $LENS; do
        for c in $CONFIGS; do run_config "$g" "$L" "$c" || break 2; done
      done
    fi
  else
    say "Group $g server could not start; skipping group $g"
  fi
  stop_server
done

n_files=$(( $(echo $RUN_GROUPS | wc -w) * $(echo $LENS | wc -w) * $(echo $CONFIGS | wc -w) ))
python "$HERE/check_run.py" "$OUT" --expect "$N_EXPECT" --expect_files "$n_files" --eval_dir "$EVAL_DIR" \
  --imp_dir "$IMP" --criteria > "$OUT/summary.txt" 2>&1
status=$?
cat "$OUT/summary.txt" >> "$LOG/run.log"
if [ "$MODE" = smoke ]; then
  if [ $status = 0 ]; then touch "$SMOKE_OK"; say "Smoke run passed"; else say "Smoke run FAILED; see $OUT/summary.txt"; fi
  exit $status
fi
if [ "$MODE" = val ]; then
  if [ $status = 0 ]; then loop_sha > "$VAL_OK"; say "Validation run passed"; else say "Validation run FAILED; see $OUT/summary.txt"; fi
fi
rm -f "$LOG/run.pid"
cd "$ROOT/improve_results" && tar czf "$RUN_ID.tgz" "$RUN_ID"
say "===== All done (checks: $([ $status = 0 ] && echo passed || echo FAILED)); archive: $ROOT/improve_results/$RUN_ID.tgz ====="
if [ "$AUTO_SHUTDOWN" = 1 ]; then
  say "Shutting down in $SHUTDOWN_DELAY_MIN minute(s)"
  sync
  sleep $((SHUTDOWN_DELAY_MIN * 60))
  $SHUTDOWN_CMD
fi
exit $status
