#!/bin/bash
# Documented fallback of eval_crystal_strata.py (protocol revision 18): identity files of the five main runs with the
# batch size of the training evaluation. Single Pro instance; always powers off at the end.
cd "${COFFEE_ROOT:-$(cd "$(dirname "$0")/.." && pwd)}/revision/work" || exit 1
case "$(hostname)" in *HOST-ID-B*) ;; *) echo "wrong host $(hostname), nothing done"; exit 1 ;; esac
export PYTHONDONTWRITEBYTECODE=1 NO_ALBUMENTATIONS_UPDATE=1 HF_HOME="${HF_HOME:-$HOME/.cache/huggingface}" HF_HUB_OFFLINE=1
P="${COFFEE_PY:-python}"; L=results/rev_eval_extra/logs
say() { echo "$(date '+%F %T') $*"; }
off() { say "powering off in 60 s"; sync; sleep 60; /usr/bin/shutdown; }
setsid bash -c "sleep 7200; /usr/bin/shutdown" > /dev/null 2>&1 < /dev/null &
trap off EXIT
say start
CUDA_VISIBLE_DEVICES=0 OMP_NUM_THREADS=16 timeout 3600 $P scripts/rev_extra/infer_crystal.py --part test --device cuda \
  --runs main_recipe_s0 main_recipe_s1 main_recipe_s2 main_recipe_s3 main_recipe_s4 --out results/rev_extra/crystal_main_b8 > $L/infer_crystal_main_b8.log 2>&1
say "infer_crystal main batch 8 exit $?"
say GPU-B8-DONE
