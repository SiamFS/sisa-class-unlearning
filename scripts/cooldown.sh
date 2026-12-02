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
N=results/COOLDOWN_NEXT                         # epoch of the next rest request (shown on the phone page)
H=logs/rest_history.txt                         # "<rest start epoch> <rest end epoch>" per finished rest
trap 'rm -f "$F" "$N"; log "watcher stopped"; exit 0' INT TERM

next=$(( $(date +%s) + ${FIRST_AFTER_MIN:-$((WORK_H * 60))} * 60 ))
printf 'NEXT_AT=%s\nWORK_H=%s\nREST_MIN=%s\nCYCLE_START=%s\n' "$next" "$WORK_H" "$REST_MIN" "$(date +%s)" > "$N"
log "watcher started: rest ${REST_MIN} min after every ${WORK_H} h of work; first rest requested at $(date -r $next '+%H:%M')"
while true; do
  while [ "$(date +%s)" -lt "$next" ]; do
    [ -f results/PAUSE ] && { rm -f "$F" "$N"; log "shift over: watcher exits"; exit 0; }
    sleep 30
  done
  e=$(end_epoch)
  if [ -n "$e" ] && [ $(( e - $(date +%s) )) -lt 3600 ]; then log "less than 1 h of shift left: no rest needed"; rm -f "$N"; exit 0; fi
  printf 'REST_MIN=%s\n' "$REST_MIN" > "$F"
  log "rest requested (${REST_MIN} min); starts when the current experiment finishes"
  until_=""
  while [ -f "$F" ]; do                         # removed by the resting process when the rest is over
    u=$(grep REST_UNTIL "$F" 2>/dev/null | cut -d= -f2); [ -n "$u" ] && until_=$u
    [ -f results/PAUSE ] && { rm -f "$F" "$N"; log "shift over: watcher exits"; exit 0; }
    sleep 30
  done
  [ -n "$until_" ] && echo "$(( until_ - REST_MIN * 60 )) $(date +%s)" >> "$H"
  log "rest over: next rest after ${WORK_H} h"
  next=$(( $(date +%s) + WORK_H * 3600 ))
  printf 'NEXT_AT=%s\nWORK_H=%s\nREST_MIN=%s\nCYCLE_START=%s\n' "$next" "$WORK_H" "$REST_MIN" "$(date +%s)" > "$N"
done
