#!/bin/bash
# CPU-only analyses of protocol revision 14 that need nothing from the GPU runs (runs on the shared machine)
cd "${COFFEE_ROOT:-$(cd "$(dirname "$0")/.." && pwd)}/revision/work" || exit 1
export PY="${COFFEE_PY:-python}" CUDA_VISIBLE_DEVICES="" PYTHONDONTWRITEBYTECODE=1 NO_ALBUMENTATIONS_UPDATE=1
L=results/rev_eval_extra/logs; mkdir -p $L
run() { n=$1; shift; echo "$(date '+%F %T') start $n"; "$@" >> $L/$n.log 2>&1; rc=$?; echo "$(date '+%F %T') end $n exit $rc"; return $rc; }
for k in 0 1 2 3 4; do OMP_NUM_THREADS=16 run tta_reference_f$k timeout 3600 $PY scripts/rev_extra/tta_reference.py --device cpu --folds $k || exit 1; done
OMP_NUM_THREADS=16 run eval_reference timeout 900 $PY scripts/rev_extra/eval_reference.py || exit 1
OMP_NUM_THREADS=1 run data_disclosure timeout 3600 $PY scripts/rev_extra/data_disclosure.py --workers 16 || echo "disclosure failed, continuing"
OMP_NUM_THREADS=16 run thesis_metrics timeout 900 $PY scripts/rev_extra/thesis_metrics.py || echo "thesis_metrics failed, continuing"
echo CPU-CHAIN-DONE
