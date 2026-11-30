#!/usr/bin/env python
"""Launch one stage of the CV matrix across folds, round-robin over GPUs.

Runs of the paper (run from the project root with the coffee-env python):
  python scripts/run_cv.py --stage step2 --folds 0 1 2 3 4 --gpus 0 1                       # unet_pc448_reg
  python scripts/run_cv.py --stage step3 --model oracle_maps --gpus 0 1                      # step3_oracle_maps
  python scripts/run_cv.py --stage step3 --model unet_pc448_reg --gpus 0 1                   # step3_unet_pc448_reg
  python scripts/run_cv.py --stage step3 --model unet_pc448_reg --name unet_pc448_reg_s1 --extra "--seed 1"
Folds whose metrics.json already exists are skipped.
"""
import argparse
import os
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
PY = sys.executable
CACHE = str(Path(os.environ.get('COFFEE_CACHE') or Path(os.environ.get('COFFEE_ROOT') or Path(__file__).resolve().parents[3]) / 'cache'))


def cmd_for(stage, model, name, fold, extra):
    if stage == 'step2':
        # SEM->EDS map model; its defaults reproduce unet_pc448_reg (the initialisation of the end-to-end U-Net)
        name = name or 'unet_pc448_reg'
        out = ROOT / 'results/cv5' / name / f'fold{fold}'
        c = [PY, '-m', 'flow.train_step2', '--model', 'unet', '--name', name, '--fold', str(fold), '--out', str(out),
             '--cache_dir', CACHE]
    elif stage == 'step3':
        # model: oracle_maps (reader on the true EDS maps) | <step-2 cache name, e.g. unet_pc448_reg> (staged pipeline)
        name = name or model
        out = ROOT / 'results/cv5' / f'step3_{name}' / f'fold{fold}'
        if model == 'oracle_maps':
            c = [PY, '-m', 'cbm.train_step3', '--mode', 'oracle_maps', '--fold', str(fold), '--out', str(out)]
        else:
            c = [PY, '-m', 'cbm.train_step3', '--mode', 'unet', '--fold', str(fold), '--out', str(out),
                 '--maps_dir', str(Path(CACHE) / model / f'fold{fold}')]
    else:
        raise ValueError(stage)
    if extra:
        c += extra.split()
    return c, out, out / 'metrics.json'


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--stage', required=True, choices=['step2', 'step3'])
    ap.add_argument('--model', default='unet_pc448_reg', help='step3: oracle_maps or a step-2 cache name')
    ap.add_argument('--name', default=None)
    ap.add_argument('--folds', type=int, nargs='+', default=[0, 1, 2, 3, 4])
    ap.add_argument('--gpus', type=int, nargs='+', default=[0, 1])
    ap.add_argument('--per_gpu', type=int, default=1, help='concurrent jobs per GPU')
    ap.add_argument('--extra', default='')
    ap.add_argument('--force', action='store_true')
    args = ap.parse_args()

    jobs = []
    for f in args.folds:
        c, out, done = cmd_for(args.stage, args.model, args.name, f, args.extra)
        if done.exists() and not args.force:
            print(f'skip fold {f}: {done} exists')
            continue
        jobs.append((f, c, out))
    slots = [(g, i) for g in args.gpus for i in range(args.per_gpu)]
    running = {}
    env = dict(os.environ, PYTHONPATH=str(ROOT / 'src'), NO_ALBUMENTATIONS_UPDATE='1')
    env.setdefault('HF_HUB_OFFLINE', '1')   # all pretrained weights are pre-cached (see scripts/setup_env.sh)
    while jobs or running:
        for slot in list(slots):
            if slot in running or not jobs:
                continue
            f, c, out = jobs.pop(0)
            Path(out).mkdir(parents=True, exist_ok=True)
            log = open(Path(out) / f'stdout_fold{f}.txt', 'a')
            e = dict(env, CUDA_VISIBLE_DEVICES=str(slot[0]))
            print(f'[gpu{slot[0]}] fold {f}: {" ".join(c)}', flush=True)
            running[slot] = (subprocess.Popen(c, cwd=ROOT, env=e, stdout=log, stderr=subprocess.STDOUT), f, log)
        for slot, (p, f, log) in list(running.items()):
            if p.poll() is not None:
                log.close()
                print(f'[gpu{slot[0]}] fold {f} finished with code {p.returncode}', flush=True)
                del running[slot]
        time.sleep(10)


if __name__ == '__main__':
    main()
