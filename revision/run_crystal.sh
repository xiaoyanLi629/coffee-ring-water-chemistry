#!/bin/bash
cd "${COFFEE_ROOT:-$(cd "$(dirname "$0")/.." && pwd)}/revision/work" || exit 1
P="${COFFEE_PY:-python}"; E=../crystal_manual/review/review2_2026-11-29.json; L=results/rev_eval/formal_logs
for s in "scripts/rev/eval_crystal.py" "scripts/rev_extra/eval_crystal_sens.py"; do
  n=$(basename $s .py); echo "$(date '+%F %T') start $n"
  OMP_NUM_THREADS=16 timeout 3600 $P $s $E > $L/${n}_r13.log 2>&1; rc=$?
  echo "$(date '+%F %T') end $n exit $rc"; [ $rc -ne 0 ] && { echo STOPPED; exit 1; }
done
echo ALL-DONE
