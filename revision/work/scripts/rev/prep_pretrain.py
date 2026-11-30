#!/usr/bin/env python
"""SEM->EDS pretraining runs on the revision splits: src/flow/train_step2.py with the settings of unet_pc448_reg.

  python scripts/rev/prep_pretrain.py                                     # print every command, one per line
  python scripts/rev/prep_pretrain.py --check                             # settings vs the unet_pc448_reg checkpoints, splits, leakage
  python scripts/rev/prep_pretrain.py --tag session --res 448 --fold 0 --run   # run one (skipped if metrics.json exists)

Recipe split at 448 is not retrained (results/cv5/unet_pc448_reg, read only, is reused). Every command passes --name
and --out: the defaults of train_step2 point at the unet_pc448_reg run. --no_cache: no map cache is needed (seed caches
come from scripts/rev/prep_crystal_seeds.py). --skip_test 1: the test split is not evaluated; to evaluate a finished
run later, repeat its command with --cache_only --skip_test 0. The resized-image cache ($COFFEE_PRECACHE, default
$COFFEE_CACHE/pre) is keyed by image size and registration hash only; these runs read the same images
with the same registration as before, so they share it safely.
"""
import argparse
import os
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
SPLITS = {'recipe': 'data/splits/cv5_seed2026.json', 'session': 'data/splits/session5.json',
          'sessiondev': 'cache/splits/session_dev5.json'}
JOBS = [('sessiondev', 448), ('recipe', 896), ('sessiondev', 896), ('session', 448), ('session', 896)]
# as stored in results/cv5/unet_pc448_reg/fold*/best.pt['args']
SETTINGS = dict(model='unet', root='data', epochs=150, batch=8, lr=0.0001, patience=25, workers=6, crop=0, eval_down=224,
                aug_extra='none', target_smooth=0.0, seed=0, encoder='resnet34', loss='poisson', loss_scale=1.0, corr_w=2.0,
                corr_sigma=2.0, eval_sigma=4.0, select='img_r', eds_align='data/derived/eds_registration.json',
                sem_streak_p=0.0, sem_destripe=0)
ENV = dict(PYTHONPATH='src', HF_HOME=os.environ.get('HF_HOME') or os.path.expanduser('~/.cache/huggingface'), HF_HUB_OFFLINE='1', NO_ALBUMENTATIONS_UPDATE='1')


def argv(tag, res, fold):
    assert (tag, res) in JOBS, f'{tag} {res}: not a run of this script (recipe 448 = unet_pc448_reg)'
    name = f'unet_pc{res}_{tag}'
    a = ['-m', 'flow.train_step2', '--name', name, '--fold', str(fold), '--split', SPLITS[tag],
         '--out', f'results/cv5/{name}/fold{fold}', '--image_size', str(res)]
    for k, v in SETTINGS.items():
        if k == 'corr_sigma':
            v = v * (res // 448)      # same physical blur at 896 (protocol revision 4)
        a += [f'--{k}', str(v)]
    return a + ['--no_cache', '--skip_test', '1']


def check():
    os.chdir(ROOT); sys.path.insert(0, str(ROOT / 'src'))
    os.environ.setdefault('NO_ALBUMENTATIONS_UPDATE', '1')
    import torch
    from data.dataset import CoffeeRingDataset
    from data.splits import load_split
    for f in range(5):
        c = torch.load(f'results/cv5/unet_pc448_reg/fold{f}/best.pt', map_location='cpu', weights_only=False)['args']
        diff = {k: (c.get(k), v) for k, v in SETTINGS.items() if c.get(k) != v}
        assert not diff and c['image_size'] == 448 and c['fold'] == f and c['split'] == SPLITS['recipe'] and c['target_npz'] is None, (f, diff)
    print('settings equal to unet_pc448_reg folds 0-4')
    for tag, path in SPLITS.items():
        for f in range(5):
            tr, va, te = load_split(path, f)
            ds = {n: CoffeeRingDataset('data', k, (448, 448)).samples for n, k in (('train', tr), ('val', va), ('test', te))}
            rec = {n: {s['recipe'] for s in v} for n, v in ds.items()}
            ids = {n: {(s['recipe'], s['rep']) for s in v} for n, v in ds.items()}
            assert not rec['train'] & rec['test'] and not rec['val'] & rec['test'] and not rec['train'] & rec['val'], (tag, f)
            assert len(set.union(*ids.values())) == sum(len(v) for v in ids.values()) and all(ids.values()), (tag, f)
            print(f'{tag:10s} fold{f}: droplets train {len(ids["train"])} val {len(ids["val"])} test {len(ids["test"])}; no shared recipe')


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--check', action='store_true'); ap.add_argument('--run', action='store_true')
    ap.add_argument('--tag', choices=list(SPLITS)); ap.add_argument('--res', type=int); ap.add_argument('--fold', type=int)
    a = ap.parse_args()
    if a.check:
        check(); return
    jobs = [(t, r, f) for t, r in JOBS for f in range(5)
            if (a.tag is None or t == a.tag) and (a.res is None or r == a.res) and (a.fold is None or f == a.fold)]
    if a.run:
        assert len(jobs) == 1, '--run takes exactly one --tag --res --fold'
        t, r, f = jobs[0]
        out = ROOT / f'results/cv5/unet_pc{r}_{t}/fold{f}'
        if (out / 'metrics.json').exists():
            print('done already:', out); return
        out.mkdir(parents=True, exist_ok=True)
        with open(out / 'stdout.log', 'a') as log:
            sys.exit(subprocess.run([sys.executable] + argv(t, r, f), cwd=ROOT, env=dict(os.environ, **ENV), stdout=log,
                                    stderr=subprocess.STDOUT).returncode)
    env = ' '.join(f'{k}={v}' for k, v in ENV.items())
    for t, r, f in jobs:
        print(f'{env} {sys.executable} ' + ' '.join(argv(t, r, f)))


if __name__ == '__main__':
    main()
