#!/bin/bash
# Machine check for group B (its full-read results on one machine came out about 9 points below the reproduction).
# On an idle machine: start the group-B server exactly as in the reproduction (run_all.sh: V0 engine, default
# parameters), run the fixed greedy probe (probe_logprobs.py, one request at a time, nothing else on the server),
# then run B 28K with the authors' unmodified code and the reproduction's command (--api recurrent), writing into a
# new directory. Stops the server at the end. Does not shut the machine down.
# Usage: setsid nohup bash diag_b.sh <run name> <probe tag> > /root/autodl-tmp/tmp/diag_<tag>.out 2>&1 &
# Expects <ROOT>/improve_results/<run name>/prompts_B200_16.json (probe_logprobs.py extract) and probe_logprobs.py
# next to this script.
set -u
NAME=$1 TAG=$2
export PATH=/root/miniconda3/bin:$PATH
export VLLM_USE_V1=0
ROOT=/root/autodl-tmp
M=$ROOT/models
EVAL_DIR=$ROOT/MemAgent/taskutils/memory_eval
OUT=$ROOT/improve_results/$NAME
SERVED=Qwen/Qwen2.5-7B-Instruct
PORT=8000
mkdir -p "$OUT/logs" "$OUT/ruler_hqa_200"
LOG=$OUT/logs
say() { echo "[$(date '+%m-%d %H:%M:%S')] $*" | tee -a "$LOG/diag.log"; }
gpu_used() { nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits | head -1; }
ready() { curl -s "http://127.0.0.1:$PORT/v1/models" 2>/dev/null | grep -q "\"$SERVED\""; }

if pgrep -f "vllm serve" > /dev/null || [ "$(gpu_used)" -gt 1500 ]; then
  say "GPU busy (a vllm server is running or memory in use); not starting"; exit 1
fi
[ -f "$OUT/prompts_B200_16.json" ] || { say "missing $OUT/prompts_B200_16.json"; exit 1; }

say "===== diag $NAME ($TAG) on $(hostname) ====="
{
  date
  nvidia-smi --query-gpu=name,driver_version,memory.total --format=csv
  python -c "import vllm, torch, transformers; print('vllm', vllm.__version__, 'torch', torch.__version__, 'transformers', transformers.__version__)" 2>/dev/null
  git -C "$ROOT/MemAgent" rev-parse HEAD
  sha256sum "$EVAL_DIR/ruler_hqa.py" "$EVAL_DIR/utils/recurrent.py" "$EVAL_DIR/utils/__init__.py" \
    "$M/Qwen2.5-7B-Instruct/config.json" "$M/Qwen2.5-7B-Instruct/generation_config.json" \
    "$ROOT/hotpotqa/eval_200.json" 2>/dev/null
  echo "VLLM_USE_V1=$VLLM_USE_V1"
} > "$LOG/env.txt" 2>&1

cd "$ROOT" || exit 1
setsid nohup vllm serve "$M/Qwen2.5-7B-Instruct" --served-model-name "$SERVED" --port "$PORT" \
  >> "$LOG/serve_B.log" 2>&1 < /dev/null &
SPID=$!
say "server starting (pid $SPID)"
for _ in $(seq 180); do
  kill -0 "$SPID" 2>/dev/null || { say "server exited; see $LOG/serve_B.log"; exit 1; }
  ready && break
  sleep 10
done
ready || { say "server not ready after 30 minutes"; kill -TERM -- "-$SPID"; exit 1; }
say "server ready"

say "probe start"
python "$(dirname "$(readlink -f "$0")")/probe_logprobs.py" probe "$OUT/prompts_B200_16.json" "$OUT/probe_$TAG.json" "$SERVED" \
  > "$LOG/probe.log" 2>&1
say "probe done (exit $?)"

f=$OUT/ruler_hqa_200/Qwen-7B-5k-1k-infty.jsonl
nlines() { [ -f "$1" ] && wc -l < "$1" || echo 0; }
for try in 1 2 3; do
  [ "$(nlines "$f")" -ge 128 ] && break
  ready || { say "server not responding; stopping"; break; }
  say "authors' code, B eval_200, attempt $try ($(nlines "$f") results so far)"
  t0=$(date +%s)
  cd "$EVAL_DIR" || exit 1
  ( time env DATAROOT=$ROOT/hotpotqa SERVE_HOST=127.0.0.1 SERVE_PORT=$PORT \
      RECURRENT_CHUNK_SIZE=5000 RECURRENT_MAX_NEW=1024 RECURRENT_MAX_CONTEXT_LEN=100000000000 \
      python ruler_hqa.py --model "$SERVED" --tokenizer "$M/Qwen2.5-7B-Instruct" --api recurrent \
      --length 200 --save_dir "$OUT/ruler_hqa_200" --save_file Qwen-7B-5k-1k-infty --n_proc 256 ) \
    >> "$LOG/B_200.log" 2>&1
  echo -e "Qwen-7B-5k-1k-infty\t200\t$try\t$t0\t$(date +%s)\t$(nlines "$f")" >> "$LOG/timing.tsv"
done
n=$(nlines "$f")
acc=$(python -c "import json; r=[json.loads(l) for l in open('$f')]; print(round(100*sum(x['judge_sub_em'] for x in r)/len(r), 2))" 2>/dev/null)
say "authors' code, B eval_200 done: $n/128 results, sub_em $acc"

kill -TERM -- "-$SPID" 2>/dev/null
for _ in $(seq 60); do kill -0 "$SPID" 2>/dev/null || break; sleep 2; done
kill -KILL -- "-$SPID" 2>/dev/null
pkill -f "vllm serve" 2>/dev/null
say "server stopped; GPU memory $(gpu_used) MiB"
echo "$n $acc" > "$LOG/DONE"
