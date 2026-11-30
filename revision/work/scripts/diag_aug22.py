#!/usr/bin/env python
"""Why is MgSO4 R2 strongly negative on the session fold that holds out 2021-08-22 (Table 4)?
Prediction bias by element and level, SEM settings by session, and image/EDS intensity statistics by session."""
import os
import csv, json, sys
from pathlib import Path
import numpy as np
from PIL import Image
R = Path('results/cv5'); META = str(Path(os.environ.get('COFFEE_DATASET_ROOT') or Path(os.environ.get('COFFEE_ROOT') or Path(__file__).resolve().parents[3]).parent / 'CoffeeRing_Crystallization_Dataset') / 'metadata/samples.csv')
EL = ['C', 'Ca', 'Cl', 'Mg', 'Na', 'O', 'S']
rows = {(int(r['table']), int(r['sample']), int(r['replicate'])): r for r in csv.DictReader(open(META))}
def salts(y): return np.stack([(y[:, 0] + y[:, 4]) / 2, (y[:, 1] + (y[:, 2] - 0.5) / 2) / 2, (y[:, 6] + y[:, 3] - 0.25) / 2], 1)
def r2(p, y): return 1 - ((p - y) ** 2).sum(0) / ((y - y.mean(0)) ** 2).sum(0)
def load(run, f):
    z = np.load(R / run / f'fold{f}' / 'pred_test.npz'); o = np.argsort(z['sample_ids'])
    return z['pred'][o], z['target'][o], z['sample_ids'][o]
split = json.load(open('data/splits/session5.json'))['folds']
SESS = [f'sess_v10_s{s}' for s in range(5) if (R / f'sess_v10_s{s}' / 'fold4' / 'pred_test.npz').exists()]   # every finished seed of the full model
print('== per-fold MgSO4 / Mg / S on session folds')
for run in SESS + ['base_sess_convnext_tiny_s0', 'base_sess_tf_efficientnetv2_s_s0']:
    if not (R / run).exists(): continue
    out = []
    for f in range(5):
        P, Y, _ = load(run, f); Ps, Ys = salts(P), salts(Y)
        out.append(f'f{f}:{r2(Ps, Ys)[2]:+.2f} bias {np.mean(Ps[:, 2] - Ys[:, 2]):+.2f} sd(true) {Ys[:, 2].std():.2f}')
    print(run, ' | '.join(out))
print()
print('== fold 3 (22 Aug) detail, sess_v10 seeds averaged')
Ps = []; 
for run in SESS:
    P, Y, ids = load(run, 3); Ps.append(P)
P = np.mean(Ps, 0); keys = [tuple(x) for x in split[3]['test']]
print('n test', len(Y), 'element R2', dict(zip(EL, np.round(r2(P, Y), 2))), 'bias', dict(zip(EL, np.round((P - Y).mean(0), 2))))
S, T = salts(P), salts(Y)
lv = np.round(T[:, 2], 2)
for l in sorted(set(lv)):
    m = lv == l
    print(f'  MgSO4 {l:.2f}: n={m.sum():2d} pred {S[m, 2].mean():.2f}±{S[m, 2].std():.2f}  Mg pred {P[m, 3].mean():.2f} (true {Y[m, 3].mean():.2f})  S pred {P[m, 6].mean():.2f} (true {Y[m, 6].mean():.2f})')
print('  Spearman pred vs true MgSO4:', round(float(np.corrcoef(np.argsort(np.argsort(S[:, 2])), np.argsort(np.argsort(T[:, 2])))[0, 1]), 3))
print()
print('== SEM settings per session for Table 4 and neighbours')
from collections import Counter, defaultdict
g = defaultdict(list)
for k, r in rows.items(): g[(r['session'], r['table'])].append(r)
for (d, t), rs in sorted(g.items()):
    c = lambda f: dict(Counter(r[f] for r in rs))
    print(d, 'T' + t, len(rs), c('sem_signal'), 'mag', c('sem_mag'), 'kV', c('sem_kv'), 'wd', c('sem_wd_mm'), 'spot', c('sem_spot'), 'px', c('sem_px_rel'), 'eds', c('eds_export'), 'MgSO4', dict(sorted(Counter(r['MgSO4_mM'] for r in rs).items())))
print()
print('== image statistics per session (mean over droplets): SEM mean/std, EDS mean intensity of Mg and S, and slope vs true level')
stat = defaultdict(list)
for k, r in rows.items():
    p = Path('data') / r['path']
    if not (p / 'sem.jpg').exists(): continue
    sem = np.asarray(Image.open(p / 'sem.jpg').convert('L'), np.float32)
    v = dict(sem_mean=sem.mean(), sem_std=sem.std())
    for e in ['Mg', 'S', 'Ca', 'Cl', 'Na']:
        im = np.asarray(Image.open(p / f'{e}.jpeg').convert('L'), np.float32); v[e] = im.mean()
    v['MgSO4'] = float(r['MgSO4_mM']); v['CaCl2'] = float(r['CaCl2_mM'])
    stat[(r['session'], r['table'])].append(v)
for (d, t), vs in sorted(stat.items()):
    a = {k: np.array([v[k] for v in vs]) for k in vs[0]}
    sl = lambda e, c: np.polyfit(a[c], a[e], 1)[0] if a[c].std() > 0 else float('nan')
    print(f'{d} T{t} n={len(vs):3d} SEM {a["sem_mean"].mean():6.1f}/{a["sem_std"].mean():5.1f}  Mg {a["Mg"].mean():5.1f} S {a["S"].mean():5.1f} Ca {a["Ca"].mean():5.1f} Cl {a["Cl"].mean():5.1f} Na {a["Na"].mean():5.1f} | slope S~MgSO4 {sl("S","MgSO4"):+.2f} Mg~MgSO4 {sl("Mg","MgSO4"):+.2f} Ca~CaCl2 {sl("Ca","CaCl2"):+.2f}')

# Residual (pred - true) MgSO4 at equal true level, per imaging day: session-held-out vs recipe-grouped CV.
# If 22 Aug is over-predicted only when the day is held out, the offset is learnt from session appearance, not a property of the residues.
import re
from collections import defaultdict
M = {r['droplet_id']: r for r in rows.values()}
def resid(runs):
    d = defaultdict(list)
    for f in range(5):
        Ps = []
        for run in runs: P, Y, ids = load(run, f); Ps.append(salts(P)[:, 2])
        for i, p, y in zip(ids, np.mean(Ps, 0), salts(Y)[:, 2]):
            t, s, r = re.match(r'T(\d)_S(\d+)_(\d)_rep', i).groups(); m = M[f'T{t}_S{s}_R{r}']
            d[(m['session'], round(float(y), 2))].append(p - y)
    resid.raw = d
    return {k: round(float(np.mean(v)), 2) for k, v in sorted(d.items())}
print()
print('== MgSO4 residual by (day, true level)')
a = resid(SESS); ra = resid.raw; b = resid(['e2e_v10', 'e2e_v10_s1', 'e2e_v10_s2'])
for k in a: print(k, 'session-held-out', f'{a[k]:+.2f}', ' recipe-CV', f'{b.get(k, float("nan")):+.2f}')

# Over-prediction on 22 Aug by magnification (session protocol, seed mean): if it is the same at every magnification,
# image scale is not the cause.
print()
print('== 22 Aug MgSO4 residual by magnification, session-held-out (sess_v10 seeds)')
dm = defaultdict(list)
for f in [3]:
    Ps = [salts(load(r, f)[0])[:, 2] for r in SESS]
    _, Y, ids = load('sess_v10_s0', f)
    for i, pp, y in zip(ids, np.mean(Ps, 0), salts(Y)[:, 2]):
        t_, s_, r_ = re.match(r'T(\d)_S(\d+)_(\d)_rep', i).groups(); mm = M[f'T{t_}_S{s_}_R{r_}']
        if mm['session'] == '2021-08-22': dm[mm['sem_mag']].append(pp - y)
for k in sorted(dm, key=float): print(f'  {k}x: n={len(dm[k]):2d} mean residual {np.mean(dm[k]):+.2f}')

# Macros for the manuscript (manuscript/e2e/numbers_aug22.tex): per-fold MgSO4 spread, MAE and within-day ranking on the
# 22 Aug fold against the other session folds, and the residual at 0.5/0.75 mM with the day held out vs in training.
from scipy.stats import spearmanr
def fold_stats(runs, f):
    out = []
    for run in runs:
        P, Y, _ = load(run, f); p, y = salts(P)[:, 2], salts(Y)[:, 2]
        out.append((np.abs(p - y).mean(), spearmanr(p, y)[0], r2(p[:, None], y[:, None])[0], y.std()))
    return np.mean(out, 0)
mac = {}
for tag, runs in [('Full', SESS), ('ConvNeXt', [f'base_sess_convnext_tiny_s{s}' for s in range(3)])]:
    runs = [r for r in runs if (R / r / 'fold4' / 'pred_test.npz').exists()]
    st = {f: fold_stats(runs, f) for f in range(5)}
    mac[f'Aug{tag}MAE'] = f'{st[3][0]:.2f}'; mac[f'Aug{tag}MAEother'] = f'{np.mean([st[f][0] for f in range(5) if f != 3]):.2f}'
    mac[f'Aug{tag}Spear'] = f'{st[3][1]:.2f}'; mac[f'Aug{tag}Rsq'] = f'{st[3][2]:.1f}'.replace('-', '$-$')
    mac['AugSd'] = f'{st[3][3]:.2f}'; mac['AugSdOther'] = f'{min(st[f][3] for f in range(5) if f != 3):.2f}--{max(st[f][3] for f in range(5) if f != 3):.2f}'
mid = lambda d: np.mean([d[('2021-08-22', l)] for l in (0.5, 0.75)])
mac['AugResidHeld'] = f'+{mid(a):.2f}'; mac['AugResidCV'] = f'+{mid(b):.2f}'
# droplet-weighted mean residual of the other held-out days at the same two levels
oth = [x for (d, l), v in ra.items() if d != '2021-08-22' and l in (0.5, 0.75) for x in v]
mac['AugResidOther'] = f'{np.mean(oth):+.2f}'.replace('-', '$-$')
txt = '% generated by scripts/diag_aug22.py -- do not edit\n' + ''.join(f'\\newcommand{{\\{k}}}{{{v}}}\n' for k, v in mac.items())
Path('manuscript/e2e/numbers_aug22.tex').write_text(txt); print(txt)
