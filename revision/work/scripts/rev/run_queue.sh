#!/bin/bash
# Start the job scheduler (scripts/rev/run_queue.py) on a rented instance: bootstrap, offline environment, power-off watchdog.
#
# usage: bash scripts/rev/run_queue.sh [options below] LIST [LIST...] [run_queue.py options, e.g. --max_per_gpu 4]
#   --shutdown 0|1   1 (default): power off when the scheduler stops, and at the latest after --max_hours
#   --max_hours H    watchdog limit in hours (default 24; decimals allowed)
#   --bootstrap 0|1  1 (default): run revision/pro_bootstrap.sh first (idempotent)
#   --queue_dir DIR  default revision/queue
#   --bg             detach (setsid + nohup) and return at once; the log is in <queue_dir>/logs/
#   --print_plan     only print what would be done, then exit
# Options of this script and the lists come first; everything from the first other option on goes to run_queue.py, e.g.
#   --idle_exit_min 30   several instances on one list: leave (and power off) when only others' jobs can progress
#   --only REGEX         start only matching jobs (smoke tests; include the jobs they depend on, use --shutdown 0)
#
# The instance is powered off also when the bootstrap or the scheduler fails. It stays on only if the scheduler is
# stopped by hand (Ctrl-C, or  pkill -TERM -f 'run_queue.py '  ; exit 130); the watchdog then remains armed. On
# the shared machine neither the bootstrap nor a power-off is ever done. Only one run_queue.sh runs per instance (otherwise the
# first to finish would power off under the other): give all lists to one. After a power cycle run the same command again.
# The watchdog is a process of the instance: it is armed anew by every start and does not survive a power-off.
#
# example (on a Pro instance):
#   cd $COFFEE_ROOT/revision/work
#   bash scripts/rev/run_queue.sh --max_hours 20 --bg ../queue/lists/dev.jsonl
set -u
HERE=$(cd "$(dirname "$(readlink -f "$0")")" && pwd -P)
WORK=$(cd "$HERE/../.." && pwd -P)
REV=$(dirname "$WORK")
SHUTDOWN=1; MAX_HOURS=24; BOOTSTRAP=1; BG=0; PLAN=0
SHUTDOWN_CMD=${SHUTDOWN_CMD:-/usr/bin/shutdown}
QUEUE_DIR=${QUEUE_DIR:-$REV/queue}
PY=${PY:-${COFFEE_PY:-$(command -v python || command -v python3)}}
GRACE=${GRACE:-180}                                   # seconds before the fallback power-off of this script
PIDFILE=${PIDFILE:-/tmp/rev_watchdog.pid}             # local to the instance
LOCKFILE=${LOCKFILE:-/tmp/rev_runner.lock}            # local to the instance: one run_queue.sh at a time
LISTS=(); REST=()
while [ $# -gt 0 ]; do
  case "$1" in
    --shutdown) SHUTDOWN=$2; shift 2 ;;
    --max_hours) MAX_HOURS=$2; shift 2 ;;
    --bootstrap) BOOTSTRAP=$2; shift 2 ;;
    --queue_dir) QUEUE_DIR=$2; shift 2 ;;
    --shutdown_cmd) SHUTDOWN_CMD=$2; shift 2 ;;
    --bg) BG=1; shift ;;
    --print_plan) PLAN=1; shift ;;
    -*) REST=("$@"); break ;;
    *) [ -f "$1" ] || { echo "no such job list: $1" >&2; exit 2; }; LISTS+=("$(readlink -f "$1")"); shift ;;
  esac
done
[ ${#LISTS[@]} -gt 0 ] || { echo "give at least one job list (see the head of $0)" >&2; exit 2; }
case "$SHUTDOWN$BOOTSTRAP" in 00|01|10|11) ;; *) echo "--shutdown and --bootstrap take 0 or 1" >&2; exit 2 ;; esac
[[ $MAX_HOURS =~ ^[0-9]+(\.[0-9]+)?$ ]] && [[ ! $MAX_HOURS =~ ^0+(\.0+)?$ ]] || { echo "--max_hours must be a positive number" >&2; exit 2; }
mkdir -p "$QUEUE_DIR" && QUEUE_DIR=$(cd "$QUEUE_DIR" && pwd -P) || exit 2

PROTECTED=0
case "$(hostname) ${AutoDLContainerUUID:-}" in *PROTECTED-HOST-ID*) PROTECTED=1 ;; esac
POWER=0; i=0                       # does the command power off? (command itself, bare name or a system binary directory)
for w in $SHUTDOWN_CMD; do
  case "$w" in shutdown|poweroff|halt|reboot|/bin/*|/sbin/*|/usr/bin/*|/usr/sbin/*) c=$w ;; *) c=; [ $i = 0 ] && c=$w ;; esac
  case "${c##*/}" in shutdown|poweroff|halt|reboot) POWER=1 ;; esac
  i=$((i+1))
done
if [ $PROTECTED = 1 ]; then
  BOOTSTRAP=0
  if [ $POWER = 1 ] && [ "$SHUTDOWN" = 1 ]; then echo "the shared machine: power-off disabled"; SHUTDOWN=0; fi
fi
if [ $PLAN = 1 ]; then
  echo "lists     ${LISTS[*]}"; echo "queue     $QUEUE_DIR"; echo "protected $PROTECTED"; echo "bootstrap $BOOTSTRAP"
  echo "shutdown  $SHUTDOWN ($SHUTDOWN_CMD, watchdog ${MAX_HOURS} h)"; echo "python    $PY"; echo "options   ${REST[*]:-}"
  exit 0
fi
# a typo in the options or a broken list must show up now, before anything starts (run_queue.py needs only the standard library)
CHECKPY=               # the image's own python first: $PY is missing on a fresh instance (or half unpacked after a power cut)
for c in "${COFFEE_BASE_PY:-}" "$(command -v python3)" "$PY"; do [ -x "$c" ] && { CHECKPY=$c; break; }; done
if [ -n "$CHECKPY" ]; then
  (cd "$WORK" && "$CHECKPY" "$HERE/run_queue.py" "${LISTS[@]}" --queue_dir "$QUEUE_DIR" ${REST[@]+"${REST[@]}"} --dry_run >/dev/null) \
    || { echo "run_queue.py rejects these arguments or lists; nothing was started" >&2; exit 2; }
fi
BUSY="another run_queue.sh is active on this instance (lock $LOCKFILE); nothing was started"
if command -v flock >/dev/null; then
  ( flock -n 9 ) 9>>"$LOCKFILE" || { echo "$BUSY" >&2; exit 2; }
fi
if [ $BG = 1 ]; then
  setsid nohup bash "$HERE/run_queue.sh" --shutdown "$SHUTDOWN" --max_hours "$MAX_HOURS" --bootstrap "$BOOTSTRAP" --queue_dir "$QUEUE_DIR" \
    --shutdown_cmd "$SHUTDOWN_CMD" "${LISTS[@]}" ${REST[@]+"${REST[@]}"} >/dev/null 2>&1 </dev/null &
  echo "started in the background (shutdown $SHUTDOWN, watchdog $MAX_HOURS h); logs in $QUEUE_DIR/logs/, status in $QUEUE_DIR/status/"
  exit 0
fi

if command -v flock >/dev/null; then                 # held until this script ends; not passed on to child processes
  exec 9>>"$LOCKFILE"; flock -n 9 || { echo "$BUSY" >&2; exit 2; }
fi
mkdir -p "$QUEUE_DIR/logs"
LOG="$QUEUE_DIR/logs/runner_$(hostname)_$(date +%m%d_%H%M%S)_$$.log"
exec > >(exec 9>&-; exec tee -i -a "$LOG") 2>&1
export HF_HOME="${HF_HOME:-$HOME/.cache/huggingface}" HF_HUB_OFFLINE=1 OMP_NUM_THREADS=3 NO_ALBUMENTATIONS_UPDATE=1
echo "$(date '+%F %T') run_queue.sh on $(hostname): shutdown $SHUTDOWN, max $MAX_HOURS h, log $LOG"

if [ "$SHUTDOWN" = 1 ]; then
  old=$(cat "$PIDFILE" 2>/dev/null || true)
  if [ -n "$old" ] && grep -qa rev_watchdog "/proc/$old/cmdline" 2>/dev/null; then kill -- "-$old" 2>/dev/null && echo "replaced the watchdog $old"; fi
  setsid bash -c 'sleep "$1"
    { echo "$(date "+%F %T") watchdog: $1 reached, powering off" >> "$2"; sync; } & p=$!
    for ((i = 0; i < 60; i++)); do kill -0 "$p" 2>/dev/null || break; sleep 1; done   # hung shared storage must not stop the power-off
    $3' \
    rev_watchdog "${MAX_HOURS}h" "$LOG" "$SHUTDOWN_CMD" >/dev/null 2>&1 </dev/null 9>&- &
  WATCHDOG=$!; echo "$WATCHDOG" > "$PIDFILE"
  echo "watchdog armed (process group $WATCHDOG): power off in $MAX_HOURS h at the latest"
fi

finish() {
  rc=$1
  echo "$(date '+%F %T') scheduler stopped with exit code $rc"
  if [ "$SHUTDOWN" = 1 ]; then
    if [ "$rc" = 130 ]; then
      echo "stopped by hand: not powering off; the watchdog stays armed (cancel: kill -- -$WATCHDOG)"
    else
      echo "fallback power-off in $GRACE s"; sleep "$GRACE"; sync; $SHUTDOWN_CMD
    fi
  fi
  exit "$rc"
}

if [ "$BOOTSTRAP" = 1 ]; then
  bash "$REV/pro_bootstrap.sh" 9>&- || { echo "pro_bootstrap.sh failed"; finish 11; }
fi
cd "$WORK" || finish 11
"$PY" -u "$HERE/run_queue.py" "${LISTS[@]}" --queue_dir "$QUEUE_DIR" --shutdown "$SHUTDOWN" --shutdown_cmd "$SHUTDOWN_CMD" ${REST[@]+"${REST[@]}"}      # keeps fd 9 (the lock); Popen does not pass it on to jobs
finish $?
