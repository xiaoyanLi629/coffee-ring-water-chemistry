#!/usr/bin/env python
"""Analyses of the final ensemble's test predictions (CPU only; reads results/cv5/<run>/fold*/pred_test.npz).

  A1 per-salt R2 and predicted-vs-true scatter
  A2 error by design level (bias at the extremes)
  A3 recipe-level evaluation (average the 5 replicate droplets of a recipe)
  A4 replicate consistency (share of prediction variance between recipes)
  A5 ensemble spread as uncertainty (spread vs |error|, interval coverage)
  A6 acquisition batch: R2 by SEM detector mode and day; within-day NaHCO3 ranking on days with two Tables
  A7 water hardness classes from predicted Ca + Mg
Writes results/analysis/e2e_analysis.json and PNG figures next to it.
usage: e2e_analysis.py [run ...]   (default: the 7-run final ensemble)
"""
import os
import json
import sys
from pathlib import Path

import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from scipy.stats import spearmanr

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / 'results/analysis'; OUT.mkdir(parents=True, exist_ok=True)
META = Path(os.environ.get('COFFEE_DATASET_ROOT') or Path(os.environ.get('COFFEE_ROOT') or Path(__file__).resolve().parents[3]).parent / 'CoffeeRing_Crystallization_Dataset') / 'metadata/samples.csv'
EL = ['C', 'Ca', 'Cl', 'Mg', 'Na', 'O', 'S']
FINAL = ['e2e_v10', 'e2e_v10_s1', 'e2e_v10_s2', 'e2e_v10tv', 'e2e_v10tv_s1', 'e2e_v10tv_s2', 'e2e_v10tv_s3']
SALTS = ['NaHCO3', 'CaCl2', 'MgSO4']
LEVELS = [[0.25, 0.5, 0.75, 1.0, 2.0], [0.5, 0.75, 1.0, 1.5, 2.0], [0.25, 0.5, 0.75, 1.0, 2.0]]
MGCL2 = 0.25


def to_salts(y):
    """(N,7) element mM -> (N,3) salt mM, least squares over the 6 elements that carry each salt (O shared)."""
    c, ca, cl, mg, na, o, s = (y[:, i] for i in range(7))
    nah = (c + na) / 2
    cac = (ca + (cl - 2 * MGCL2) / 2) / 2
    mgs = (s + (mg - MGCL2)) / 2
    return np.stack([nah, cac, mgs], 1)


def r2(p, y):
    return 1 - ((p - y) ** 2).sum(0) / ((y - y.mean(0)) ** 2).sum(0)


def load(runs):
    """-> per fold: members (M,N,7), target (N,7), ids (N,)"""
    F = []
    for f in range(5):
        P, Y, ids = [], None, None
        for r in runs:
            z = np.load(ROOT / 'results/cv5' / r / f'fold{f}' / 'pred_test.npz')
            o = np.argsort(z['sample_ids']); P.append(z['pred'][o]); Y = z['target'][o]; ids = z['sample_ids'][o]
        F.append((np.stack(P), Y, ids))
    return F


def meta():
    import csv
    rows = {r['droplet_id']: r for r in csv.DictReader(open(META))}
    def key(sid):                     # 'T1_S5_1_rep' -> 'T1_S5_R1'
        t, s, rep = sid.split('_')[:3]; return f'{t}_{s}_R{rep}'
    return rows, key


def main():
    runs = sys.argv[1:] or FINAL
    F = load(runs); res = {'runs': runs}
    rows, key = meta()
    # pooled arrays (each droplet appears in exactly one test fold)
    M = np.concatenate([m for m, _, _ in F], 1); Y = np.concatenate([y for _, y, _ in F]); ids = np.concatenate([i for _, _, i in F])
    fold = np.concatenate([np.full(len(i), f) for f, (_, _, i) in enumerate(F)])
    P = M.mean(0); Ps, Ys = to_salts(P), to_salts(Y)

    # A1: fold-mean R2 (the headline protocol) per element and per salt
    fr2 = np.array([r2(m.mean(0), y) for m, y, _ in F]); fr2s = np.array([r2(to_salts(m.mean(0)), to_salts(y)) for m, y, _ in F])
    res['A1'] = dict(R2_mean=float(fr2.mean()), R2_el={e: float(v) for e, v in zip(EL, fr2.mean(0))},
                     R2_salt={s: float(v) for s, v in zip(SALTS, fr2s.mean(0))}, R2_per_fold=[float(x) for x in fr2.mean(1)],
                     MAE_salt_mM={s: float(v) for s, v in zip(SALTS, np.abs(Ps - Ys).mean(0))})
    fig, ax = plt.subplots(1, 3, figsize=(12, 4))
    for j in range(3):
        lv = np.array(LEVELS[j]); jit = np.random.default_rng(0).uniform(-0.03, 0.03, len(Ys))
        ax[j].scatter(Ys[:, j] + jit, Ps[:, j], s=6, alpha=0.4)
        mu = [Ps[np.isclose(Ys[:, j], l), j].mean() for l in lv]; ax[j].plot(lv, mu, 'o-', c='k', label='mean per level')
        ax[j].plot([0, 2.2], [0, 2.2], '--', c='gray'); ax[j].set_title(f'{SALTS[j]}  R² {fr2s.mean(0)[j]:.2f}')
        ax[j].set_xlabel('true (mM)'); ax[j].set_ylabel('predicted (mM)')
    ax[0].legend(); fig.tight_layout(); fig.savefig(OUT / 'A1_scatter_salts.png', dpi=150); plt.close(fig)

    # A2: bias and |error| by design level
    A2 = {}
    for j, s in enumerate(SALTS):
        A2[s] = {str(l): dict(n=int(np.isclose(Ys[:, j], l).sum()), bias=float((Ps[:, j] - Ys[:, j])[np.isclose(Ys[:, j], l)].mean()),
                              mae=float(np.abs(Ps[:, j] - Ys[:, j])[np.isclose(Ys[:, j], l)].mean())) for l in LEVELS[j]}
    res['A2'] = A2

    # A3: recipe level (average the replicate droplets of a recipe within its test fold)
    rec = np.array(['_'.join(i.split('_')[:2]) for i in ids])
    A3 = []
    for f in range(5):
        k = fold == f; u = np.unique(rec[k])
        pr = np.stack([P[k][rec[k] == r].mean(0) for r in u]); yr = np.stack([Y[k][rec[k] == r][0] for r in u])
        A3.append((r2(pr, yr), r2(to_salts(pr), to_salts(yr))))
    res['A3'] = dict(R2_recipe=float(np.mean([a.mean() for a, _ in A3])),
                     R2_recipe_salt={s: float(np.mean([b[j] for _, b in A3])) for j, s in enumerate(SALTS)},
                     n_recipes=int(len(np.unique(rec))))
    # how many droplets are needed: average n random replicates per recipe
    rng = np.random.default_rng(0); curve = {}
    for n in range(1, 6):
        vals = []
        for _ in range(20):
            sc = []
            for f in range(5):
                k = fold == f; u = np.unique(rec[k]); pr, yr = [], []
                for r in u:
                    idx = np.where(k & (rec == r))[0]; pick = rng.choice(idx, min(n, len(idx)), replace=False)
                    pr.append(P[pick].mean(0)); yr.append(Y[idx[0]])
                sc.append(r2(np.array(pr), np.array(yr)).mean())
            vals.append(np.mean(sc))
        curve[n] = float(np.mean(vals))
    res['A3']['R2_vs_n_droplets'] = curve

    # A4: replicate consistency: between-recipe share of predicted salt variance (intra-class correlation, one-way)
    A4 = {}
    for j, s in enumerate(SALTS):
        g = [Ps[rec == r, j] for r in np.unique(rec)]
        within = np.mean([x.var(ddof=1) for x in g if len(x) > 1]); total = Ps[:, j].var(ddof=1)
        gt = [Ys[rec == r, j] for r in np.unique(rec)]
        A4[s] = dict(icc=float(1 - within / total), within_sd_mM=float(np.sqrt(within)))
    res['A4'] = A4

    # A5: ensemble spread vs error
    sd = to_salts(M.reshape(-1, 7)).reshape(M.shape[0], M.shape[1], 3).std(0); err = np.abs(Ps - Ys)
    A5 = {}
    for j, s in enumerate(SALTS):
        lo, hi = np.percentile(to_salts(M.reshape(-1, 7)).reshape(M.shape[0], M.shape[1], 3)[:, :, j], [5, 95], axis=0)
        A5[s] = dict(spearman_spread_err=float(spearmanr(sd[:, j], err[:, j])[0]), coverage_member_range=float(((Ys[:, j] >= lo) & (Ys[:, j] <= hi)).mean()))
    res['A5'] = A5

    # A6: acquisition batch
    mode = np.array([rows[key(i)]['sem_signal'] for i in ids]); day = np.array([rows[key(i)]['sem_date'] for i in ids])
    table = np.array([rows[key(i)]['table'] for i in ids])
    A6 = {'by_mode': {}, 'by_day': {}, 'two_table_days': {}}
    for m in np.unique(mode):
        k = mode == m; A6['by_mode'][m] = dict(n=int(k.sum()), R2_salt={s: float(v) for s, v in zip(SALTS, r2(Ps[k], Ys[k]))})
    for d in np.unique(day):
        k = day == d; tabs = np.unique(table[k])
        A6['by_day'][d] = dict(n=int(k.sum()), tables=tabs.tolist(), mode=np.unique(mode[k]).tolist())
        if len(tabs) > 1:   # NaHCO3 differs between Tables: can the model rank NaHCO3 within one day / one detector mode?
            A6['two_table_days'][d] = dict(n=int(k.sum()), tables=tabs.tolist(),
                                           spearman_NaHCO3=float(spearmanr(Ps[k, 0], Ys[k, 0])[0]),
                                           R2_salt={s: float(v) for s, v in zip(SALTS, r2(Ps[k], Ys[k]))})
    # within-day R2 of the salts that vary within a day (CaCl2, MgSO4): removes day-level offsets
    for j, s in [(1, 'CaCl2'), (2, 'MgSO4')]:
        num = den = 0
        for d in np.unique(day):
            k = day == d
            num += ((Ps[k, j] - Ys[k, j]) ** 2).sum(); den += ((Ys[k, j] - Ys[k, j].mean()) ** 2).sum()
        A6[f'within_day_R2_{s}'] = float(1 - num / den)
    res['A6'] = A6

    # A7: hardness (mg/L as CaCO3 = 100.09 * (Ca + Mg) mM), USGS classes
    def hard(y): return 100.09 * (y[:, 1] + y[:, 3])
    edges = [0, 60, 120, 180, 1e9]; names = ['soft', 'moderately hard', 'hard', 'very hard']
    hp, ht = np.digitize(hard(P), edges[1:-1]), np.digitize(hard(Y), edges[1:-1])
    conf = np.zeros((4, 4), int)
    for a, b in zip(ht, hp): conf[a, b] += 1
    res['A7'] = dict(classes=names, accuracy=float((hp == ht).mean()), within_one_class=float((np.abs(hp - ht) <= 1).mean()),
                     confusion_true_rows=conf.tolist(), R2_hardness=float(r2(hard(P)[:, None], hard(Y)[:, None])[0]),
                     MAE_mgL=float(np.abs(hard(P) - hard(Y)).mean()))

    (OUT / 'e2e_analysis.json').write_text(json.dumps(res, indent=1))
    print(json.dumps(res, indent=1)[:6000])


if __name__ == '__main__':
    main()
