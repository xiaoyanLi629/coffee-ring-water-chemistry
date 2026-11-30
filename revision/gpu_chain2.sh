#!/bin/bash
# GPU analyses of protocol revision 14 on two Pro instances (role A: 1 card, role B: 2 cards); always powers off at the end.
# usage: gpu_chain2.sh A|B
cd "${COFFEE_ROOT:-$(cd "$(dirname "$0")/.." && pwd)}/revision/work" || exit 1
ROLE=$1
case "$ROLE:$(hostname)" in A:*HOST-ID-B*) G=1; SHARDS="0 1" ;; B:*HOST-ID-C*) G=2; SHARDS="2 3 4 5" ;; *) echo "role $ROLE does not match host $(hostname), nothing done"; exit 1 ;; esac
export PYTHONDONTWRITEBYTECODE=1 NO_ALBUMENTATIONS_UPDATE=1 HF_HOME="${HF_HOME:-$HOME/.cache/huggingface}" HF_HUB_OFFLINE=1
P="${COFFEE_PY:-python}"; L=results/rev_eval_extra/logs; S=../cache/_selftest_extra/iv
mkdir -p $L
say() { echo "$(date '+%F %T') [$ROLE] $*"; }
off() { say "powering off in 60 s"; sync; sleep 60; /usr/bin/shutdown; }
setsid bash -c "sleep 54000; echo \"\$(date '+%F %T') [$ROLE] watchdog: 15 h reached, powering off\" >> $PWD/$L/gpu_chain_$ROLE.log; sync; /usr/bin/shutdown" > /dev/null 2>&1 < /dev/null &
trap off EXIT
run() { n=$1; shift; say "start $n"; "$@" >> $L/$n.log 2>&1; rc=$?; say "end $n exit $rc"; return $rc; }

# step 0: validation droplets only (timing and reproduction); stop everything if it fails
OMP_NUM_THREADS=16 run iv_val_donors_$ROLE $P scripts/rev_extra/iv_donors.py --part val --folds 0 --out $S/donors_gpu_$ROLE || exit 1
CUDA_VISIBLE_DEVICES=0 OMP_NUM_THREADS=16 run iv_timing_$ROLE timeout 1800 $P scripts/rev_extra/iv_selftest.py timing --device cuda --tag gpu_$ROLE || exit 1
CUDA_VISIBLE_DEVICES=0 OMP_NUM_THREADS=16 run iv_val_gpu_$ROLE timeout 3600 $P scripts/rev_extra/iv_run.py --part val --device cuda --folds 0 --runs main_recipe_s0 --donors $S/donors_gpu_$ROLE --out $S/run_gpu_$ROLE || exit 1
say "STEP0-OK"

# interventions: 6 shards in total, 2 per card, one retry per shard (the script resumes)
shard() { i=$1; c=$2; for a in 1 2; do CUDA_VISIBLE_DEVICES=$c OMP_NUM_THREADS=10 run iv_test_s$i timeout 43200 $P scripts/rev_extra/iv_run.py --part test --device cuda --shard $i/6 && return 0; say "shard $i attempt $a failed"; done; return 1; }
pids=(); k=0; for i in $SHARDS; do shard $i $((k % G)) & pids+=($!); k=$((k+1)); sleep 20; done
iv_ok=1; for p in "${pids[@]}"; do wait $p || iv_ok=0; done
say "INTERVENTIONS-$ROLE ok=$iv_ok"

if [ $ROLE = A ]; then
  CUDA_VISIBLE_DEVICES=0 OMP_NUM_THREADS=16 run sem_only_check timeout 7200 $P scripts/rev_extra/sem_only_check.py --device cuda; say "sem_only rc=$?"
  # timing last, on an otherwise idle card
  CUDA_VISIBLE_DEVICES=0 OMP_NUM_THREADS=16 run cost_rev timeout 7200 $P scripts/rev_extra/cost_rev.py --device cuda; say "cost rc=$?"
else
  blockA() { CUDA_VISIBLE_DEVICES=0 OMP_NUM_THREADS=16 run infer_res448_val timeout 14400 $P scripts/rev_extra/infer_res448.py --stage val --device cuda && CUDA_VISIBLE_DEVICES=0 OMP_NUM_THREADS=16 run infer_res448_test timeout 14400 $P scripts/rev_extra/infer_res448.py --stage test --device cuda; }
  blockC() { CUDA_VISIBLE_DEVICES=1 OMP_NUM_THREADS=16 run mf_export_val timeout 7200 $P scripts/rev_extra/map_fidelity.py export --runs unet_pc896_recipe --parts val --save r4 --device cuda && CUDA_VISIBLE_DEVICES=1 OMP_NUM_THREADS=16 run mf_export_test timeout 7200 $P scripts/rev_extra/map_fidelity.py export --runs unet_pc896_recipe unet_pc448_reg --parts test --save maps --device cuda; }
  blockD() { CUDA_VISIBLE_DEVICES=1 OMP_NUM_THREADS=16 run infer_crystal timeout 14400 $P scripts/rev_extra/infer_crystal.py --part test --device cuda; }
  blockA & a=$!; blockC & c=$!; wait $c; say "mf_export rc=$?"; blockD; say "crystal infer rc=$?"; wait $a; say "res448 rc=$?"
fi
say "GPU-CHAIN-$ROLE-DONE"
