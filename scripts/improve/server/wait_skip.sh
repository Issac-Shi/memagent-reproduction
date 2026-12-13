#!/usr/bin/env bash
# Wait until a run_skip.sh run reaches a stage, then print the end of its log.
# Usage: bash wait_skip.sh <RUN_ID> <stage> [max minutes, default 60]
#   server:<G>             group G's server is ready (e.g. server:A)
#   config:<G>_<L>_<cfg>   that configuration is done (e.g. config:A_200_full)
#   done                   the whole run finished
# Returns early when the run finishes, a failure is logged, or the run process stops.
# Exit codes: 0 stage reached (or the run finished), 1 timeout, 2 run process stopped without finishing,
#             3 failure in the log (a server could not start), 4 usage error.
RUN=${1:-}
STAGE=${2:-}
MAX=${3:-60}
ROOT=${ROOT:-/root/autodl-tmp}
R=$ROOT/improve_results/$RUN
LOG=$R/logs/run.log
case "$STAGE" in
  server:?)  g=${STAGE#server:}; PAT="Group $g server ready" ;;
  config:*)  IFS=_ read -r g L cfg <<< "${STAGE#config:}"; PAT="Group $g eval_$L $cfg done" ;;
  done)      PAT="===== All done" ;;
  *)         echo "Usage: $0 <RUN_ID> <server:G | config:G_L_cfg | done> [max minutes]"; exit 4 ;;
esac
FAIL='server failed to start|server not ready after|server could not start'

alive() { [ -f "$R/logs/run.pid" ] && kill -0 "$(cat "$R/logs/run.pid")" 2>/dev/null; }

rc=1
for ((i = 0; i < MAX * 2; i++)); do                 # check every 30 seconds
  if grep -qF "$PAT" "$LOG" 2>/dev/null || grep -qF "===== All done" "$LOG" 2>/dev/null; then rc=0; break; fi
  if grep -qE "$FAIL" "$LOG" 2>/dev/null; then rc=3; break; fi
  if ! alive; then                                  # the pid file is removed just before the final log line
    sleep 60
    if grep -qF "===== All done" "$LOG" 2>/dev/null; then rc=0; else rc=2; fi
    break
  fi
  sleep 30
done
date
tail -n 12 "$LOG" 2>/dev/null | cut -c1-300
if [ "${STAGE%%:*}" = server ] && [ -f "$R/logs/serve_$g.log" ]; then
  echo "-- serve_$g: engine and KV cache"
  grep -E 'Initializing a V|# cuda blocks|Maximum concurrency|max_model_len' "$R/logs/serve_$g.log" | head -n 5 | cut -c1-300
fi
echo "wait_skip: stage $STAGE, exit $rc"
exit $rc
