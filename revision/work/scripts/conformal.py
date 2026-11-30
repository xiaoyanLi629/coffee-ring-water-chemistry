#!/usr/bin/env python
"""Cross-conformal prediction intervals for the 7-run ensemble.

For each test fold f, the absolute residuals of the other four folds' test droplets calibrate a per-salt quantile q_alpha;
the interval for fold f is prediction +/- q_alpha. Reports coverage and mean width at 80 / 90 / 95 % per salt, for single
droplets and for recipe means (5 droplets averaged; recipe residuals calibrated the same way).
Writes results/analysis/conformal.json.
"""
import json
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]; R = ROOT / 'results/cv5'
ENS = ['e2e_v10', 'e2e_v10_s1', 'e2e_v10_s2', 'e2e_v10tv', 'e2e_v10tv_s1', 'e2e_v10tv_s2', 'e2e_v10tv_s3']
SALTS = ['NaHCO3', 'CaCl2', 'MgSO4']


def to_salts(y):
    return np.stack([(y[:, 0] + y[:, 4]) / 2, (y[:, 1] + (y[:, 2] - 0.5) / 2) / 2, (y[:, 6] + y[:, 3] - 0.25) / 2], 1)


def main():
    F = []
    for f in range(5):
        L = [np.load(R / r / f'fold{f}' / 'pred_test.npz') for r in ENS]; o = [np.argsort(z['sample_ids']) for z in L]
        P = np.mean([z['pred'][oo] for z, oo in zip(L, o)], 0); Y = L[0]['target'][o[0]]; ids = L[0]['sample_ids'][o[0]]
        rec = np.array(['_'.join(s.split('_')[:2]) for s in ids])
        F.append((to_salts(P), to_salts(Y), rec))
    out = {}
    for level, name in [(('drop', 0), 'droplet'), (('rec', 0), 'recipe_mean')]:
        res = {}
        data = []
        for Ps, Ys, rec in F:
            if name == 'recipe_mean':
                u = np.unique(rec); Ps = np.stack([Ps[rec == r].mean(0) for r in u]); Ys = np.stack([Ys[rec == r][0] for r in u])
            data.append((Ps, Ys))
        for alpha in (0.8, 0.9, 0.95):
            cov, wid = [], []
            for f in range(5):
                cal = np.concatenate([np.abs(data[g][0] - data[g][1]) for g in range(5) if g != f]); n = len(cal)
                q = np.quantile(cal, min(1.0, np.ceil((n + 1) * alpha) / n), axis=0)             # finite-sample conformal quantile per salt
                Ps, Ys = data[f]; cov.append((np.abs(Ps - Ys) <= q).mean(0)); wid.append(2 * q)
            res[f'{int(alpha * 100)}'] = dict(coverage=dict(zip(SALTS, np.mean(cov, 0).round(3).tolist())), width_mM=dict(zip(SALTS, np.mean(wid, 0).round(3).tolist())))
        out[name] = res
    (ROOT / 'results/analysis/conformal.json').write_text(json.dumps(out, indent=1)); print(json.dumps(out, indent=1))


if __name__ == '__main__':
    main()
