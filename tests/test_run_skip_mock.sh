#!/usr/bin/env bash
# Local end-to-end test of the server scripts (run_skip.sh val/full, run_mhm.sh) with stand-ins: `vllm serve` is
# tests/mock_vllm.py, nvidia-smi reports memory in use while the mock runs, setsid/pkill are simple shims, and
# a fake vllm module gives the version check something to read (a fake torch, which would break transformers,
# is used only to write env_info.json for the manifest step). Everything else is the real code: pre-check,
# validation run and its criteria, probe gate, stage chain, failure handling, resume, then make_manifest.py,
# verify_results.py and analyze_mhm.py on the outputs. Windows Git Bash (uses tasklist/taskkill) and port 8000.
# Usage (repository root): bash tests/test_run_skip_mock.sh [work dir]
set -u
REPO=$(cd "$(dirname "$0")/.." && pwd)
W=${1:-$(mktemp -d)}
rm -rf "$W"; mkdir -p "$W"
W=$(cd "$W" && pwd)
echo "work dir: $W"
FAILS=0
ok()   { echo "  ok   $*"; }
fail() { echo "  FAIL $*"; FAILS=$((FAILS + 1)); }
expect() { if eval "$1"; then ok "$2"; else fail "$2"; fi; }

# ---- layout of the server's data disk
mkdir -p "$W/bin" "$W/pyfake/vllm" "$W/pyfake_torch/torch" "$W/models" "$W/hotpotqa" "$W/hotpotqa_val" \
         "$W/scripts/improve" "$W/improvements" "$W/MemAgent/taskutils" "$W/improve_results/probe_ref" "$W/mocklogs"
echo '__version__ = "0.8.2"' > "$W/pyfake/vllm/__init__.py"
echo '__version__ = "2.6.0+cu124"' > "$W/pyfake_torch/torch/__init__.py"
for m in RL-MemoryAgent-7B Qwen2.5-7B-Instruct; do
  cp -r "$REPO/downloads/qwen_tokenizer" "$W/models/$m"
  python -I -c "import json,sys; p=sys.argv[1]; c=json.load(open(p)); c['tokenizer_class']='PreTrainedTokenizerFast'; json.dump(c, open(p,'w'))" \
    "$W/models/$m/tokenizer_config.json"
done
cp "$REPO"/downloads/hotpotqa_eval/eval_{200,400}.json "$W/hotpotqa/"
cp "$REPO"/downloads/hotpotqa_val/eval_{200,400}.json "$W/hotpotqa_val/"
cp "$REPO"/scripts/improve/server/*.sh "$REPO"/scripts/improve/server/*.py "$W/scripts/improve/"
cp "$REPO"/improvements/*.py "$W/improvements/"
cp -r "$REPO/third_party/MemAgent/taskutils/memory_eval" "$W/MemAgent/taskutils/"
touch "$W/improve_results/.smoke_ok"
cp "$REPO/results/2026-11-29_B_diag-842/prompts_B200_16.json" "$W/improve_results/probe_ref/prompts.json"

export MOCK=$REPO/tests/mock_vllm.py MOCK_PID=$W/mock.pid MOCK_LOGDIR=$W/mocklogs
cat > "$W/bin/vllm" <<'EOF'
#!/usr/bin/env bash
[ "$1" = serve ] || exit 1
shift 2
while [ $# -gt 0 ]; do case $1 in --served-model-name) name=$2; shift 2 ;; --port) port=$2; shift 2 ;; *) shift ;; esac; done
python -I "$MOCK" --port "$port" --served-model-name "$name" --log "$MOCK_LOGDIR/req_$(date +%s%N).jsonl" --pid-file "$MOCK_PID" &
child=$!
trap '[ -f "$MOCK_PID" ] && taskkill //F //PID "$(cat "$MOCK_PID")" > /dev/null 2>&1; rm -f "$MOCK_PID"; exit 0' TERM INT
wait $child
EOF
cat > "$W/bin/nvidia-smi" <<'EOF'
#!/usr/bin/env bash
if [ -f "$MOCK_PID" ] && tasklist //FI "PID eq $(cat "$MOCK_PID")" 2>/dev/null | grep -qi python; then echo 2000; else echo 0; fi
EOF
printf '#!/usr/bin/env bash\nexec "$@"\n' > "$W/bin/setsid"
cat > "$W/bin/pkill" <<'EOF'
#!/usr/bin/env bash
[ -f "$MOCK_PID" ] && taskkill //F //PID "$(cat "$MOCK_PID")" > /dev/null 2>&1
rm -f "$MOCK_PID"
exit 0
EOF
chmod +x "$W"/bin/*
export PATH=$W/bin:$PATH PYTHONPATH=$W/pyfake PYTHONIOENCODING=utf-8 ROOT=$W
RS=$W/scripts/improve/run_skip.sh
RM=$W/scripts/improve/run_mhm.sh
SHUT=$W/shutdown_called

# group B probe reference: the mock's own output (on the GPU server it is probe_842.json)
python -I "$MOCK" --port 8000 --served-model-name Qwen/Qwen2.5-7B-Instruct --log "$W/mocklogs/ref.jsonl" --pid-file "$MOCK_PID" &
sleep 2
python -I "$W/scripts/improve/probe_logprobs.py" probe "$W/improve_results/probe_ref/prompts.json" \
  "$W/improve_results/probe_ref/probe_B.json" Qwen/Qwen2.5-7B-Instruct 8000 > /dev/null
pkill -f "vllm serve"; sleep 1

echo "1. pre-check refuses multi-head full runs before a validation run, and unknown names"
RUN_ID=T_pre RUN_GROUPS=B LENS=200 CONFIGS="h4" FOREGROUND=1 bash "$RS" full > "$W/pre.out" 2>&1
expect '[ $? = 1 ] && grep -q "run .*val. first" "$W/pre.out"' "multi-head full run refused without a passed val run"
RUN_ID=T_pre RUN_GROUPS=B LENS=200 CONFIGS="q30h" bash "$RS" full > "$W/pre2.out" 2>&1
expect '[ $? = 2 ] && grep -q "unknown configuration name: q30h" "$W/pre2.out"' "unknown configuration name refused"

echo "2. validation run (groups A and B, 4 questions, 56K and 28K, h4 and q30h4), probe gate"
RUN_ID=T_val N_VAL=4 PROBE=1 FOREGROUND=1 bash "$RS" val > "$W/val.out" 2>&1
rc=$?
expect '[ $rc = 0 ]' "val run exit 0"
expect 'grep -q "Validation run passed" "$W/improve_results/T_val/logs/run.log"' "validation passed"
expect '[ "$(cat "$W/improve_results/.val_ok")" = "$(sha256sum "$W/improvements/recurrent_improved.py" | cut -d" " -f1)" ]' \
  ".val_ok holds the loop's SHA-256"
expect 'grep -q "Group A probe recorded as the reference" "$W/improve_results/T_val/logs/run.log"' "A probe recorded"
expect 'grep -q "Group B probe identical to the reference" "$W/improve_results/T_val/logs/run.log"' "B probe identical"
expect '[ "$(ls "$W"/improve_results/T_val/ruler_hqa_*/*.jsonl | wc -l)" = 8 ]' "8 result files"
expect '[ -f "$W/improve_results/T_val.tgz" ]' "archive packed"

echo "3. chain, stage 1 (group B, 128 test questions, 56K and 28K, h4 and q30h4)"
DATE=T DEADMAN_MIN=600 STAGES="1" AUTO_SHUTDOWN=0 SHUTDOWN_CMD="touch $SHUT" bash "$RM" > "$W/chain1.out" 2>&1
rc=$?
expect '[ $rc = 0 ]' "chain exit 0"
expect 'grep -q "stage 1 (T_B_mhm-1) passed" "$W/improve_results/run_mhm_T.log"' "stage 1 passed"
expect 'grep -q "^All checks passed (4 result files)" "$W/improve_results/T_B_mhm-1/summary.txt"' "4 files, checks passed"
expect 'grep -q "Group B probe identical" "$W/improve_results/T_B_mhm-1/logs/run.log"' "stage 1 probe gate passed"
expect '[ ! -f "$SHUT" ]' "no shutdown with AUTO_SHUTDOWN=0"
kill "$(cat "$W/improve_results/run_mhm_deadman.pid")" 2>/dev/null

echo "4. resume: a passed stage is skipped"
DATE=T DEADMAN_MIN=600 STAGES="1" AUTO_SHUTDOWN=0 SHUTDOWN_CMD="touch $SHUT" bash "$RM" > "$W/chain1b.out" 2>&1
expect 'grep -q "stage 1 (T_B_mhm-1): already passed; skipping" "$W/improve_results/run_mhm_T.log"' "stage 1 skipped"
kill "$(cat "$W/improve_results/run_mhm_deadman.pid")" 2>/dev/null

echo "5. a probe that differs stops the chain, later stages are not started, a shutdown follows"
cp "$W/improve_results/probe_ref/probe_B.json" "$W/probe_B.good"
python -I -c "import json,sys; p=sys.argv[1]; d=json.load(open(p)); d[0]['text']='changed'; json.dump(d, open(p,'w'))" \
  "$W/improve_results/probe_ref/probe_B.json"
DATE=T DEADMAN_MIN=600 STAGES="2 3" MINUTE=1 FAIL_SHUTDOWN_MIN=2 SHUTDOWN_CMD="touch $SHUT" bash "$RM" > "$W/chain2.out" 2>&1
rc=$?
expect '[ $rc = 1 ]' "chain exit 1"
expect 'grep -q "Group B probe DIFFERS" "$W/improve_results/T_B_mhm-2/logs/run.log"' "probe difference logged"
expect 'grep -q "stage 2 (T_B_mhm-2) FAILED" "$W/improve_results/run_mhm_T.log"' "stage 2 failed"
expect '! grep -q "stage 3" "$W/improve_results/run_mhm_T.log"' "stage 3 not started"
expect '[ ! -d "$W/improve_results/T_B_mhm-2/ruler_hqa_400" ] || [ -z "$(ls "$W/improve_results/T_B_mhm-2/ruler_hqa_400")" ]' \
  "no evaluation after a failed probe"
sleep 4
expect '[ -f "$SHUT" ]' "shutdown after the failed stage"
rm -f "$SHUT"
kill "$(cat "$W/improve_results/run_mhm_deadman.pid")" 2>/dev/null
cp "$W/probe_B.good" "$W/improve_results/probe_ref/probe_B.json"

echo "6. a changed loop file invalidates the validation pass"
cp "$W/improvements/recurrent_improved.py" "$W/ri.bak"
echo "# changed" >> "$W/improvements/recurrent_improved.py"
RUN_ID=T_pre3 RUN_GROUPS=B LENS=200 CONFIGS="h4" FOREGROUND=1 bash "$RS" full > "$W/pre3.out" 2>&1
expect '[ $? = 1 ] && grep -q "with this recurrent_improved.py" "$W/pre3.out"' "refused after the loop file changed"
cp "$W/ri.bak" "$W/improvements/recurrent_improved.py"

echo "7. dead-man shutdown"
printf '#!/usr/bin/env bash\nexit 0\n' > "$W/stage_ok.sh"
DATE=T2 DEADMAN_MIN=1 MINUTE=2 STAGES="1" AUTO_SHUTDOWN=0 SHUTDOWN_CMD="touch $SHUT" RUN_SKIP=$W/stage_ok.sh bash "$RM" \
  > /dev/null 2>&1
sleep 4
expect '[ -f "$SHUT" ] && grep -q "dead-man shutdown" "$W/improve_results/run_mhm_T2.log"' "dead-man shutdown fired"
rm -f "$SHUT"

echo "8. manifest, verify_results.py, analyze_mhm.py on the outputs"
mkdir -p "$W/results"
PYTHONPATH=$W/pyfake:$W/pyfake_torch python "$W/scripts/improve/env_info.py" "$W/improve_results/T_B_mhm-1/env_info.json" \
  "$W/improvements" "$W/MemAgent" > /dev/null 2>&1
expect '[ -f "$W/improve_results/T_B_mhm-1/env_info.json" ]' "env_info.json written"
python -I "$REPO/scripts/improve/local/make_manifest.py" skip "$W/improve_results/T_B_mhm-1" "$W/results/2026-01-01_B_mhm-1" \
  --commit HEAD --description "mock test" --launcher "run_mhm.sh (mock)" > "$W/manifest.out" 2>&1
expect '[ $? = 0 ]' "make_manifest.py"
expect 'grep -q -- "--heads 4" "$W/results/2026-01-01_B_mhm-1/manifest.json" && ! grep -q "skip_rate 0.4" "$W/results/2026-01-01_B_mhm-1/manifest.json"' \
  "manifest commands carry --heads 4"
python -I "$REPO/scripts/local/verify_results.py" "$W/results" > "$W/verify.out" 2>&1
expect '[ $? = 0 ]' "verify_results.py passes"
python -I "$REPO/scripts/improve/local/analyze_mhm.py" "$W/hotpotqa" "$W/results/2026-01-01_B_mhm-1" "$REPO/results/2026-11-28_AB_skip" \
  "$REPO/results/2026-11-29_B_skip-842" --json "$W/mhm.json" > "$W/mhm.out" 2>&1
expect '[ $? = 0 ] && grep -q "Primary tests" "$W/mhm.out"' "analyze_mhm.py computes the primary tests"
expect '[ "$(grep -c "q30h4 reads the same chunks as q30: 128/128 OK" "$W/mhm.out")" = 2 ]'   "q30h4 reads what q30 read in Direction 1 (test set, 56K and 28K)"

pkill -f "vllm serve"
echo
if [ $FAILS = 0 ]; then echo "ALL PASSED"; else echo "$FAILS FAILED"; fi
exit $((FAILS > 0))
