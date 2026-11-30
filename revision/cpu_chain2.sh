#!/bin/bash
# CPU analyses of protocol revision 14 that read the GPU outputs (runs on the shared machine, waits for both GPU chains)
cd "${COFFEE_ROOT:-$(cd "$(dirname "$0")/.." && pwd)}/revision/work" || exit 1
export PY="${COFFEE_PY:-python}" CUDA_VISIBLE_DEVICES="" PYTHONDONTWRITEBYTECODE=1 NO_ALBUMENTATIONS_UPDATE=1
L=results/rev_eval_extra/logs
say() { echo "$(date '+%F %T') $*"; }
run() { n=$1; shift; say "start $n"; "$@" >> $L/$n.log 2>&1; rc=$?; say "end $n exit $rc"; return $rc; }
done_() { grep -q "GPU-CHAIN-$1-DONE" $L/gpu_chain_$1.log 2>/dev/null; }
say "waiting for the GPU chains"
for i in $(seq 1 480); do done_ A && done_ B && break; sleep 120; done
{ done_ A && done_ B; } || { say "GPU chains not finished, nothing run"; exit 1; }
sleep 60
if grep -q "INTERVENTIONS-A ok=1" $L/gpu_chain_A.log && grep -q "INTERVENTIONS-B ok=1" $L/gpu_chain_B.log; then
  OMP_NUM_THREADS=16 run eval_interventions timeout 3600 $PY scripts/rev_extra/eval_interventions.py --part test && OMP_NUM_THREADS=16 run eval_tradeoff timeout 3600 $PY scripts/rev_extra/eval_tradeoff.py --part test
  OMP_NUM_THREADS=1 run crystal_strata timeout 10800 $PY scripts/rev_extra/eval_crystal_strata.py --part test --workers 12
else say "interventions incomplete: skipping interventions and crystal strata"; fi
mf=1; for k in 0 1 2 3 4; do OMP_NUM_THREADS=16 run mf_metrics_f$k timeout 3600 $PY scripts/rev_extra/map_fidelity.py analyse --stage metrics --folds $k || mf=0; done
[ $mf = 1 ] && OMP_NUM_THREADS=16 run mf_summary timeout 3600 $PY scripts/rev_extra/map_fidelity.py analyse
C2=C0=dev_ours_C2_recipe_s0,dev_ours_C2_recipe_s1,dev_ours_C2_recipe_s2,dev_ours_C2_recipe_s3,dev_ours_C2_recipe_s4
for k in 0 1 2 3 4; do OMP_NUM_THREADS=16 run mf_c2_f$k timeout 3600 $PY scripts/rev_extra/map_fidelity.py analyse --stage metrics --folds $k --groups C0 --runs_override $C2 || break; done
OMP_NUM_THREADS=16 run eval_resolution timeout 3600 $PY scripts/rev_extra/eval_resolution.py
OMP_NUM_THREADS=16 run eval_levels timeout 3600 $PY scripts/rev_extra/eval_levels.py
OMP_NUM_THREADS=16 run mg_probes timeout 5400 $PY scripts/rev_extra/mg_probes.py
[ -f results/rev_eval_extra/interventions.json ] && OMP_NUM_THREADS=16 run old_new_table timeout 3600 $PY scripts/rev_extra/old_new_table.py
OMP_NUM_THREADS=16 run manuscript_numbers timeout 3600 $PY scripts/rev_extra/manuscript_numbers.py
say CPU-CHAIN2-DONE
