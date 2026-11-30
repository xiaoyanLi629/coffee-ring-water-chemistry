#!/bin/bash
# GPU analyses of protocol revision 14 on the 4-card Pro instance; always powers the instance off at the end.
cd "${COFFEE_ROOT:-$(cd "$(dirname "$0")/.." && pwd)}/revision/work" || exit 1
case "$(hostname)" in *HOST-ID-A*) ;; *) echo "wrong host $(hostname), nothing done"; exit 1 ;; esac
export PYTHONDONTWRITEBYTECODE=1 NO_ALBUMENTATIONS_UPDATE=1 HF_HOME="${HF_HOME:-$HOME/.cache/huggingface}" HF_HUB_OFFLINE=1
P="${COFFEE_PY:-python}"; L=results/rev_eval_extra/logs; S=../cache/_selftest_extra/iv
mkdir -p $L
say() { echo "$(date '+%F %T') $*"; }
off() { say "powering off in 60 s"; sync; sleep 60; /usr/bin/shutdown; }
setsid bash -c "sleep 72000; echo \"\$(date '+%F %T') watchdog: 20 h reached, powering off\" >> $PWD/$L/gpu_chain.log; sync; /usr/bin/shutdown" > /dev/null 2>&1 < /dev/null &
trap off EXIT
run() { n=$1; shift; say "start $n"; "$@" >> $L/$n.log 2>&1; rc=$?; say "end $n exit $rc"; return $rc; }

# step 0: validation droplets only (timing and reproduction); stop everything if it fails
OMP_NUM_THREADS=16 run iv_val_donors $P scripts/rev_extra/iv_donors.py --part val --folds 0 --out $S/donors_gpu || exit 1
CUDA_VISIBLE_DEVICES=0 OMP_NUM_THREADS=16 run iv_timing timeout 1800 $P scripts/rev_extra/iv_selftest.py timing --device cuda --tag gpu || exit 1
CUDA_VISIBLE_DEVICES=0 OMP_NUM_THREADS=16 run iv_val_gpu timeout 3600 $P scripts/rev_extra/iv_run.py --part val --device cuda --folds 0 --runs main_recipe_s0 --donors $S/donors_gpu --out $S/run_gpu || exit 1
say "STEP0-OK"

# step 3: interventions, 8 shards (2 per card), one retry per shard (the script resumes)
shard() { i=$1; for a in 1 2; do CUDA_VISIBLE_DEVICES=$((i % 4)) OMP_NUM_THREADS=10 run iv_test_s$i timeout 43200 $P scripts/rev_extra/iv_run.py --part test --device cuda --shard $i/8 && return 0; say "shard $i attempt $a failed"; done; return 1; }
pids=(); for i in 0 1 2 3 4 5 6 7; do shard $i & pids+=($!); sleep 20; done
iv_ok=1; for p in "${pids[@]}"; do wait $p || iv_ok=0; done
say "INTERVENTIONS ok=$iv_ok"

# other GPU tasks, one per card in parallel
blockA() { CUDA_VISIBLE_DEVICES=0 OMP_NUM_THREADS=16 run infer_res448_val timeout 14400 $P scripts/rev_extra/infer_res448.py --stage val --device cuda && CUDA_VISIBLE_DEVICES=0 OMP_NUM_THREADS=16 run infer_res448_test timeout 14400 $P scripts/rev_extra/infer_res448.py --stage test --device cuda; }
blockB() { CUDA_VISIBLE_DEVICES=1 OMP_NUM_THREADS=16 run sem_only_check timeout 7200 $P scripts/rev_extra/sem_only_check.py --device cuda; }
blockC() { CUDA_VISIBLE_DEVICES=2 OMP_NUM_THREADS=16 run mf_export_val timeout 7200 $P scripts/rev_extra/map_fidelity.py export --runs unet_pc896_recipe --parts val --save r4 --device cuda && CUDA_VISIBLE_DEVICES=2 OMP_NUM_THREADS=16 run mf_export_test timeout 7200 $P scripts/rev_extra/map_fidelity.py export --runs unet_pc896_recipe unet_pc448_reg --parts test --save maps --device cuda; }
blockD() { [ "$iv_ok" = 1 ] || return 1; CUDA_VISIBLE_DEVICES=3 OMP_NUM_THREADS=16 run infer_crystal timeout 14400 $P scripts/rev_extra/infer_crystal.py --part test --device cuda && OMP_NUM_THREADS=1 run crystal_strata timeout 7200 $P scripts/rev_extra/eval_crystal_strata.py --part test --workers 12; }
blockA & a=$!; blockB & b=$!; blockC & c=$!; blockD & d=$!
wait $a; say "res448 rc=$?"; wait $b; say "sem_only rc=$?"; wait $c; say "mf_export rc=$?"; wait $d; say "crystal rc=$?"

# timing last, on an otherwise idle card
CUDA_VISIBLE_DEVICES=0 OMP_NUM_THREADS=16 run cost_rev timeout 7200 $P scripts/rev_extra/cost_rev.py --device cuda
say "GPU-CHAIN-DONE"
