#!/usr/bin/env python
"""Compare groups of runs (seeds) with paired bootstrap CIs over recipes.

Groups (seed runs found automatically; a run counts only when all 5 folds have pred_test.npz):
  cv5 split : e2e_v10 (full model), the 7-run ensemble, staged pipeline, SEM-only baselines base_<net>_s*
  session   : sess_v10_s*, base_sess_resnet50_s*
Two scores per run:
  fold   - R2 per test fold, averaged over the 5 folds (the headline protocol of the cv5 split)
  pooled - R2 over all test droplets of the 5 folds together (needed for the session split, where a held-out
           day contains a single NaHCO3 level, so a per-fold NaHCO3 R2 is undefined)
Output: results/analysis/compare.json and a printed table.
"""
import json
import re
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]; R = ROOT / 'results/cv5'
SALTS = ['NaHCO3', 'CaCl2', 'MgSO4']
ENS = ['e2e_v10', 'e2e_v10_s1', 'e2e_v10_s2', 'e2e_v10tv', 'e2e_v10tv_s1', 'e2e_v10tv_s2', 'e2e_v10tv_s3']


def to_salts(y):
    return np.stack([(y[:, 0] + y[:, 4]) / 2, (y[:, 1] + (y[:, 2] - 0.5) / 2) / 2, (y[:, 6] + y[:, 3] - 0.25) / 2], 1)


def r2(p, y):
    return 1 - ((p - y) ** 2).sum(0) / ((y - y.mean(0)) ** 2).sum(0)


def load(run):
    out = []
    for f in range(5):
        p = R / run / f'fold{f}' / 'pred_test.npz'
        if not p.exists(): return None
        z = np.load(p); o = np.argsort(z['sample_ids']); P = z['pred_point'] if 'pred_point' in z else z['pred']   # staged runs keep K samples in 'pred'
        out.append((P[o], z['target'][o], z['sample_ids'][o]))
    return out


def seeds(prefix):
    runs = sorted({p.parent.parent.name for p in R.glob(f'{prefix}*/fold0/pred_test.npz')})
    return [r for r in runs if re.fullmatch(re.escape(prefix) + r'(_s\d+)?', r) and load(r)]


def ensemble(runs):
    L = [load(r) for r in runs]
    return [(np.mean([l[f][0] for l in L], 0), L[0][f][1], L[0][f][2]) for f in range(5)]


def scores(run, idx=None):
    idx = idx or [np.arange(len(run[f][2])) for f in range(5)]
    fold = np.mean([r2(run[f][0][idx[f]], run[f][1][idx[f]]) for f in range(5)], 0)
    fs = np.mean([r2(to_salts(run[f][0][idx[f]]), to_salts(run[f][1][idx[f]])) for f in range(5)], 0)
    P = np.concatenate([run[f][0][idx[f]] for f in range(5)]); Y = np.concatenate([run[f][1][idx[f]] for f in range(5)])
    return dict(fold=float(fold.mean()), fold_salt=fs, pooled=float(r2(P, Y).mean()), pooled_salt=r2(to_salts(P), to_salts(Y)))


def summarise(runs):
    S = [scores(r) for r in runs]
    m = lambda k: float(np.mean([s[k] for s in S]))
    ms = lambda k: [float(x) for x in np.mean([s[k] for s in S], 0)]
    return dict(n_seeds=len(runs), fold=m('fold'), fold_seed=[round(s['fold'], 4) for s in S], fold_salt=dict(zip(SALTS, ms('fold_salt'))),
                pooled=m('pooled'), pooled_salt=dict(zip(SALTS, ms('pooled_salt'))))


def boot(A, B, key, B_=1000, seed=0):
    """CI of mean_seeds(score(B)) - mean_seeds(score(A)); runs in A and B must share droplets fold by fold."""
    rng = np.random.default_rng(seed)
    recs = [np.array(['_'.join(s.split('_')[:2]) for s in A[0][f][2]]) for f in range(5)]; ur = [np.unique(r) for r in recs]
    val = lambda runs, idx: np.mean([scores(r, idx)[key] for r in runs])
    d0 = val(B, None) - val(A, None); ds = []
    for _ in range(B_):
        idx = [np.concatenate([np.where(recs[f] == r)[0] for r in rng.choice(ur[f], len(ur[f]))]) for f in range(5)]
        ds.append(val(B, idx) - val(A, idx))
    lo, hi = np.percentile(ds, [2.5, 97.5])
    return dict(delta=round(float(d0), 4), ci95=[round(float(lo), 4), round(float(hi), 4)])


LR = {'vit_small_patch16_224': 'lr3e5_vit_small_patch16_224', 'vit_small_patch14_dinov2': 'lr3e5_vit_small_patch14_dinov2'}   # ViTs: lr 3e-5 runs (2e-4 overfits)


def main():
    res = {'cv5': {}, 'session': {}}
    groups = {'full model (single, e2e_v10)': seeds('e2e_v10')[:5]}
    groups['full model, 7-run ensemble'] = None
    for name in ['resnet50', 'resnet101', 'densenet121', 'regnety_032', 'efficientnet_b4', 'tf_efficientnetv2_s', 'convnext_tiny', 'convnext_small', 'vit_small_patch16_224', 'vit_small_patch14_dinov2', 'swin_tiny_patch4_window7_224']:
        rs = seeds(f'base_{LR.get(name, name)}')
        if rs: groups[f'SEM-only {name}'] = rs
    for name in ['convnext_tiny', 'tf_efficientnetv2_s']:
        rs = seeds(f'base_tv_{name}')
        if rs: groups[f'SEM-only {name}, train+val'] = rs
    staged = [r for r in ['step3_unet_pc448_reg', 'step3_unet_pc448_reg_s1', 'step3_unet_pc448_reg_s2'] if load(r)]
    if staged: groups['staged pipeline (U-Net maps -> regressor)'] = staged
    ref = [load(r) for r in groups['full model (single, e2e_v10)']]
    for g, runs in groups.items():
        if runs is None:
            e = ensemble(ENS); s = scores(e)
            res['cv5'][g] = dict(n_seeds=7, fold=s['fold'], fold_salt=dict(zip(SALTS, map(float, s['fold_salt']))), pooled=s['pooled'],
                                 pooled_salt=dict(zip(SALTS, map(float, s['pooled_salt']))))
            continue
        res['cv5'][g] = summarise([load(r) for r in runs])
        if not g.startswith('full model'):
            res['cv5'][g]['full_minus_this'] = boot([load(r) for r in runs], ref, 'fold')
    for g, prefix in [('full model (session held out)', 'sess_v10'), ('SEM-only resnet50 (session held out)', 'base_sess_resnet50'), ('SEM-only convnext_tiny (session held out)', 'base_sess_convnext_tiny'), ('SEM-only tf_efficientnetv2_s (session held out)', 'base_sess_tf_efficientnetv2_s'), ('conc. loss only (session held out)', 'sess10_conconly'), ('no crystal branch (session held out)', 'sess10_nocrystal'), ('no SEM branch (session held out)', 'sess10_nosem'), ('no EDS-pretrained init (session held out)', 'sess10_noinit'), ('conc. loss only, pretrained init (session held out)', 'sess10_conconly_init')] + [(f'SEM-only {n} (session held out)', f'base_sess_{LR.get(n, n)}') for n in ['resnet101', 'densenet121', 'regnety_032', 'efficientnet_b4', 'convnext_small', 'vit_small_patch16_224', 'vit_small_patch14_dinov2', 'swin_tiny_patch4_window7_224']]:
        rs = seeds(prefix)
        if rs: res['session'][g] = summarise([load(r) for r in rs])
    b = seeds('sess_v10')
    for nm in ['resnet50', 'convnext_tiny', 'tf_efficientnetv2_s', 'convnext_small', 'efficientnet_b4', 'regnety_032', 'resnet101', 'densenet121', 'vit_small_patch16_224', 'vit_small_patch14_dinov2', 'swin_tiny_patch4_window7_224', 'conconly', 'nocrystal', 'nosem', 'noinit', 'conconly_init']:
        a = seeds(('sess10_' if nm in ('conconly', 'nocrystal', 'nosem', 'noinit', 'conconly_init') else 'base_sess_') + LR.get(nm, nm))
        if a and b:
            res['session']['full_minus_' + nm + '_pooled'] = boot([load(r) for r in a], [load(r) for r in b], 'pooled')
    (ROOT / 'results/analysis').mkdir(parents=True, exist_ok=True)
    (ROOT / 'results/analysis/compare.json').write_text(json.dumps(res, indent=1))
    for split, d in res.items():
        print(f'== {split}')
        for g, v in d.items():
            if 'fold' not in v: print(f'  {g}: {v}'); continue
            print(f"  {g:45s} n={v['n_seeds']} fold R2 {v['fold']:.3f} pooled {v['pooled']:.3f} | salts(pooled) " +
                  ' '.join(f'{k} {x:.2f}' for k, x in v['pooled_salt'].items()) + (f"  dR2 vs full {v['full_minus_this']}" if 'full_minus_this' in v else ''))


if __name__ == '__main__':
    main()
