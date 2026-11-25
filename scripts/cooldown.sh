#!/usr/bin/env bash
# Thermal duty cycle: after WORK_H hours of work, request a REST_MIN-minute rest; repeat until the shift ends.
# The rest starts at the next SAFE point (a finished experiment or between queue jobs; see common.cooldown_wait),
# so time-to-compliance measurements are never interrupted. The next WORK_H hours count from the end of the rest.
# Started by run_loop.sh at the shift start.  Manual:  nohup ./scripts/cooldown.sh > logs/cooldown.log 2>&1 &
# Options: WORK_H=8  REST_MIN=30  FIRST_AFTER_MIN=<minutes until the first rest; default WORK_H*60>
cd "$(dirname "$0")/.." || exit 1
WORK_H="${WORK_H:-8}"; REST_MIN="${REST_MIN:-30}"
F=results/COOLDOWN
end_epoch() { grep SHIFT_END_EPOCH results/SHIFT 2>/dev/null | cut -d= -f2; }
log() { echo "$(date '+%a %H:%M') $*"; }
trap 'rm -f "$F"; log "watcher stopped"; exit 0' INT TERM

next=$(( $(date +%s) + ${FIRST_AFTER_MIN:-$((WORK_H * 60))} * 60 ))
log "watcher started: rest ${REST_MIN} min after every ${WORK_H} h of work; first rest requested at $(date -r $next '+%H:%M')"
while true; do
  while [ "$(date +%s)" -lt "$next" ]; do
    [ -f results/PAUSE ] && { rm -f "$F"; log "shift over: watcher exits"; exit 0; }
    sleep 30
  done
  e=$(end_epoch)
  if [ -n "$e" ] && [ $(( e - $(date +%s) )) -lt 3600 ]; then log "less than 1 h of shift left: no rest needed"; exit 0; fi
  printf 'REST_MIN=%s\n' "$REST_MIN" > "$F"
  log "rest requested (${REST_MIN} min); starts when the current experiment finishes"
  while [ -f "$F" ]; do                         # removed by the resting process when the rest is over
    [ -f results/PAUSE ] && { rm -f "$F"; log "shift over: watcher exits"; exit 0; }
    sleep 30
  done
  log "rest over: next rest after ${WORK_H} h"
  next=$(( $(date +%s) + WORK_H * 3600 ))
done
