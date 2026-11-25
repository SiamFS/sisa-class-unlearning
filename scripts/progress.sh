#!/usr/bin/env bash
# Live progress view for the night shift. Read-only: it never starts, stops or changes anything.
# Usage:  ./scripts/progress.sh          (refreshes every 30 s; Ctrl-C to quit — the training keeps running)
#         ./scripts/progress.sh once     (print once and exit)
cd "$(dirname "$0")/.." || exit 1
INTERVAL="${INTERVAL:-30}"

show() {
  clear 2>/dev/null || printf '\033c'
  echo "=============================  NIGHT SHIFT PROGRESS  ($(date '+%a %d %b %H:%M:%S'))  ============================="
  if [ -f results/SHIFT ]; then
    end=$(grep SHIFT_END_EPOCH results/SHIFT | cut -d= -f2); now=$(date +%s)
    left=$(( (end - now) / 60 )); [ "$left" -lt 0 ] && left=0
    echo "Shift ends: $(grep '^SHIFT_END=' results/SHIFT | cut -d= -f2)   (${left} min left; wrap-up from $(grep WRAP_UP_FROM results/SHIFT | cut -d= -f2))"
  fi
  if [ -f results/COOLDOWN ]; then
    u=$(grep REST_UNTIL results/COOLDOWN | cut -d= -f2)
    if [ -n "$u" ]; then echo ">>> COOLING DOWN: GPU resting until $(date -r "$u" '+%H:%M'), then training resumes <<<"
    else echo ">>> Rest requested: starts when the current experiment finishes (then 30 min) <<<"; fi
  fi
  [ -f results/PAUSE ] && echo ">>> PAUSED (results/PAUSE exists): GPU jobs are stopping / stopped <<<"
  echo "Power:      $(pmset -g batt | head -1 | sed "s/Now drawing from //; s/'//g")  |  battery $(pmset -g batt | sed -n 2p | awk -F'\t' '{print $2}' | sed 's/ present.*//')"
  echo
  echo "---- Processes ----"
  pgrep -f "src.run_queue" >/dev/null && echo "  GPU queue runner : RUNNING" || echo "  GPU queue runner : not running"
  job=$(ps -eo command | grep -E -- "-m src\." | grep -v -e run_queue -e grep | head -1 | sed 's/.*-m //')
  echo "  Current GPU job  : ${job:-none}"
  pgrep -f "run_loop.sh" >/dev/null && echo "  Shift loop       : RUNNING" || echo "  Shift loop       : not running"
  pgrep -f "claude -p" >/dev/null && echo "  Claude (coding)  : working on a round" || echo "  Claude (coding)  : waiting (usage refill or between rounds)"
  echo
  echo "---- Queue (results/queue.txt) ----"
  total=$(grep -vc -e '^#' -e '^\s*$' results/queue.txt 2>/dev/null); done_n=0; [ -f results/queue_done.txt ] && done_n=$(wc -l < results/queue_done.txt | tr -d ' ')
  echo "  jobs finished: ${done_n:-0} / ${total:-?}"
  [ -s results/queue_failed.txt ] && { echo "  FAILED jobs:"; tail -3 results/queue_failed.txt | sed 's/^/    /'; }
  echo
  echo "---- Latest training lines of the current job ----"
  latest=$(ls -t logs/job_*.log 2>/dev/null | head -1)
  if [ -n "$latest" ]; then
    echo "  ($latest)"
    tail -n 8 "$latest" | cut -c1-140 | sed 's/^/  /'
  else
    echo "  (no job log yet)"
  fi
  echo
  echo "---- Results written (results/raw) ----"
  n=$(ls results/raw/*.json 2>/dev/null | wc -l | tr -d ' ')
  echo "  $n result files; newest:"
  ls -t results/raw/*.json 2>/dev/null | head -4 | xargs -n1 basename 2>/dev/null | sed 's/^/    /'
  echo
  echo "---- Claude's last log line ----"
  tail -n 2 "$(ls -t logs/shift_*.log 2>/dev/null | head -1)" 2>/dev/null | cut -c1-140 | sed 's/^/  /'
  echo
  echo "(refreshes every ${INTERVAL}s — Ctrl-C closes this view only; training keeps running)"
}

if [ "$1" = "once" ]; then show; exit 0; fi
while true; do show; sleep "$INTERVAL"; done
