#!/bin/bash
# Queue of end-to-end jobs. Each line of $1: TAG FOLD [extra args...]
# A job starts on the GPU with the most free memory once that GPU has >= MIN_FREE MiB free (default 11000),
# GPUS (optional, e.g. "1" or "0 1") restricts which GPUs may be used.
# then waits 240 s so the job reaches its full memory footprint (after the backbone unfreezes) before the next check.
cd /root/autodl-fs/CNN-Vision-Transformer_Model_for_Elements_Concentration_Estimation_by_Coffee-Ring_Effect_Residue_Patterns
Q=$1; MIN_FREE=${MIN_FREE:-11000}
while read -r TAG FOLD ARGS; do
  [ -z "$TAG" ] && continue
  while true; do
    read G FREE < <(nvidia-smi --query-gpu=index,memory.free --format=csv,noheader,nounits | tr -d ',' | awk -v g="${GPUS:-}" 'g=="" || index(" " g " ", " " $1 " ")' | sort -k2 -nr | head -1)
    [ "$FREE" -ge "$MIN_FREE" ] && break
    sleep 60
  done
  mkdir -p results/cv5/$TAG/fold$FOLD
  echo "$(date +%H:%M) start $TAG fold$FOLD on GPU$G ($FREE MiB free)"
  HF_HUB_OFFLINE=1 CUDA_VISIBLE_DEVICES=$G OMP_NUM_THREADS=3 nohup /root/autodl-tmp/coffee-env/bin/python src/e2e/train.py --fold $FOLD --out results/cv5/$TAG/fold$FOLD --workers 4 $ARGS > results/cv5/$TAG/fold$FOLD/stdout.log 2>&1 &
  sleep 240
done < "$Q"
echo "$(date +%H:%M) queue empty"
