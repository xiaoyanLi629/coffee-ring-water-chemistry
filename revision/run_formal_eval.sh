#!/bin/bash
# formal evaluation, CPU only; each step stops the chain on failure; outputs go to results/rev_eval
cd "${COFFEE_ROOT:-$(cd "$(dirname "$0")/.." && pwd)}/revision/work" || exit 1
L=results/rev_eval/formal_logs; mkdir -p $L
P="${COFFEE_PY:-python}"
for step in "eval_check_runs.py --stage formal" "eval_primary.py" "eval_secondary.py" "eval_day.py"; do
  n=${step%%.py*}
  echo "$(date '+%F %T') start $n"
  OMP_NUM_THREADS=16 timeout 7200 $P scripts/rev/$step > $L/$n.log 2>&1; rc=$?
  echo "$(date '+%F %T') end $n exit $rc"
  [ $rc -ne 0 ] && { echo STOPPED; exit 1; }
done
echo ALL-STEPS-DONE
