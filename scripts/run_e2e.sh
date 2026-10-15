#!/bin/bash
# usage: run_e2e.sh TAG "FOLDS" "GPUS (one per fold)" [extra args...]
cd /root/autodl-fs/CNN-Vision-Transformer_Model_for_Elements_Concentration_Estimation_by_Coffee-Ring_Effect_Residue_Patterns
TAG=$1; FOLDS=($2); GPUS=($3); shift 3
for i in "${!FOLDS[@]}"; do
  f=${FOLDS[$i]}
  mkdir -p results/cv5/$TAG/fold$f
  HF_HUB_OFFLINE=1 CUDA_VISIBLE_DEVICES=${GPUS[$i]} OMP_NUM_THREADS=3 nohup /root/autodl-tmp/coffee-env/bin/python src/e2e/train.py --fold $f --out results/cv5/$TAG/fold$f --workers 4 "$@" > results/cv5/$TAG/fold$f/stdout.log 2>&1 &
done
