#!/usr/bin/env bash
# Direction 2 (multi-head memory) on one GPU server: the test-set stages in order, each one
# `run_skip.sh full` in the foreground with the fixed-prompt probe gate (PROBE=1). Needs a passed validation run
# (`run_skip.sh val`). Stops at the first stage whose checks fail and does not start later stages.
#   1  <DATE>_B_mhm-1      group B: h4 and q30h4 at 56K, then at 28K
#   2  <DATE>_B_mhm-2      group B again: the second run, in a new server session
#   3  <DATE>_A_mhm        group A: the same configurations
#   4  <DATE>_A_mhm-112K   group A at 112K: full read, then h4
# A stage whose run directory already has a passed summary.txt is skipped, so after a failure the same command
# (or STAGES starting at the failed stage) resumes; run_skip.sh re-runs only missing questions.
# Cost limits: a dead-man shutdown DEADMAN_MIN minutes after the start in any case (set it from the account
# balance); a shutdown FAIL_SHUTDOWN_MIN minutes after a failed stage (to keep the machine, kill the PID in
# improve_results/run_mhm_fail.pid); after the last stage, a shutdown after SHUTDOWN_DELAY_MIN minutes (time to
# download), unless AUTO_SHUTDOWN=0.
# Usage: DATE=2026-11-30 DEADMAN_MIN=1100 [STAGES="1 2 3 4"] \
#          setsid nohup bash run_mhm.sh > /root/autodl-tmp/improve_results/run_mhm.out 2>&1 < /dev/null &
# Progress: tail -n 20 /root/autodl-tmp/improve_results/run_mhm_<DATE>.log, and each stage's logs/run.log.
set -u
ROOT=${ROOT:-/root/autodl-tmp}
HERE=$(cd "$(dirname "$(readlink -f "$0")")" && pwd)
RUN_SKIP=${RUN_SKIP:-$HERE/run_skip.sh}
DATE=${DATE:?set DATE, e.g. DATE=2026-11-30}
DEADMAN_MIN=${DEADMAN_MIN:?set DEADMAN_MIN from the account balance}
STAGES=${STAGES:-1 2 3 4}
FAIL_SHUTDOWN_MIN=${FAIL_SHUTDOWN_MIN:-45}
SHUTDOWN_DELAY_MIN=${SHUTDOWN_DELAY_MIN:-60}
AUTO_SHUTDOWN=${AUTO_SHUTDOWN:-1}
SHUTDOWN_CMD=${SHUTDOWN_CMD:-/usr/bin/shutdown}
MINUTE=${MINUTE:-60}         # seconds per minute (tests use a smaller value)
RES=$ROOT/improve_results
LOG=$RES/run_mhm_$DATE.log
mkdir -p "$RES"
say() { echo "[$(date '+%m-%d %H:%M:%S')] $*" | tee -a "$LOG"; }

stage_spec() {               # run id | groups | lengths | configurations
  case $1 in
    1) echo "${DATE}_B_mhm-1|B|400 200|h4 q30h4" ;;
    2) echo "${DATE}_B_mhm-2|B|400 200|h4 q30h4" ;;
    3) echo "${DATE}_A_mhm|A|400 200|h4 q30h4" ;;
    4) echo "${DATE}_A_mhm-112K|A|800|full h4" ;;
    *) return 1 ;;
  esac
}

for s in $STAGES; do stage_spec "$s" > /dev/null || { say "unknown stage: $s"; exit 2; }; done
if [ -f "$RES/run_mhm.pid" ] && kill -0 "$(cat "$RES/run_mhm.pid")" 2>/dev/null; then
  say "run_mhm.sh is already running (PID $(cat "$RES/run_mhm.pid")); not starting another"
  exit 1
fi
echo $$ > "$RES/run_mhm.pid"

( sleep $((DEADMAN_MIN * MINUTE)); echo "[$(date '+%m-%d %H:%M:%S')] dead-man shutdown after $DEADMAN_MIN minutes" >> "$LOG"
  sync; $SHUTDOWN_CMD ) > /dev/null 2>&1 < /dev/null &
echo $! > "$RES/run_mhm_deadman.pid"
say "===== run_mhm $DATE: stages $STAGES; dead-man shutdown in $DEADMAN_MIN minutes (PID $(cat "$RES/run_mhm_deadman.pid")) ====="

for s in $STAGES; do
  IFS='|' read -r run groups lens cfgs <<< "$(stage_spec "$s")"
  if grep -qs "^All checks passed" "$RES/$run/summary.txt"; then
    say "stage $s ($run): already passed; skipping"
    continue
  fi
  say "stage $s ($run): groups $groups, lengths $lens, configurations $cfgs"
  RUN_ID=$run RUN_GROUPS=$groups LENS=$lens CONFIGS=$cfgs PROBE=1 FOREGROUND=1 AUTO_SHUTDOWN=0 bash "$RUN_SKIP" full \
    >> "$RES/run_mhm.out" 2>&1 < /dev/null
  rc=$?
  if [ $rc != 0 ]; then
    say "stage $s ($run) FAILED (exit $rc); later stages not started. Shutdown in $FAIL_SHUTDOWN_MIN minutes" \
        "unless PID in $RES/run_mhm_fail.pid is killed"
    ( sleep $((FAIL_SHUTDOWN_MIN * MINUTE)); sync; $SHUTDOWN_CMD ) > /dev/null 2>&1 < /dev/null &
    echo $! > "$RES/run_mhm_fail.pid"
    rm -f "$RES/run_mhm.pid"
    exit 1
  fi
  say "stage $s ($run) passed"
done
rm -f "$RES/run_mhm.pid"
say "===== all stages passed ====="
if [ "$AUTO_SHUTDOWN" = 1 ]; then
  say "Shutting down in $SHUTDOWN_DELAY_MIN minute(s)"
  sync
  sleep $((SHUTDOWN_DELAY_MIN * MINUTE))
  $SHUTDOWN_CMD
fi
