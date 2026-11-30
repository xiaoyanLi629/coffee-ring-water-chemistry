#!/usr/bin/env python
"""Final-check script (post hoc, read-only, CPU): MgSO4 R2 of every day-held-out model on the fold that holds out 22 August,
to verify the sentence that this fold is difficult for every model.
usage (cwd = revision/work): python scripts/rev_ms/aug22_all_models.py out.json
"""
import argparse, json, sys
import numpy as np
sys.dont_write_bytecode = True
sys.path.insert(0, 'scripts/rev')
from eval_common import ROOT, Meta, Split
from eval_config import add_args, from_args
from eval_secondary import collect

ap = argparse.ArgumentParser(); add_args(ap)
args = ap.parse_args([])
cfg, results, out = from_args(args, ROOT)
meta = Meta(cfg['meta']); split = Split('session', cfg['splits']['session'], meta)
skipped = []
G = collect(cfg, results, 'session', split, meta, skipped)
fold = [k for k, f in enumerate(split.folds) if set(meta.col(f['test'], 'sem_date')) == {'2021-08-22'}]
assert len(fold) == 1
k = fold[0]
res = dict(note='post hoc check; day-held-out fold of 22 August; MgSO4 R2 per run, then mean', fold=k, skipped=skipped, models={})
for lab, (kind, g) in G.items():
    P, Y = np.asarray(g.P[k]), np.asarray(g.Y[k])
    y = Y[:, 2]
    r2 = 1 - ((P[:, :, 2] - y[None]) ** 2).sum(1) / ((y - y.mean()) ** 2).sum()
    res['models'][lab] = dict(kind=kind, n=int(len(y)), n_runs=int(P.shape[0]), R2_MgSO4=float(r2.mean()), R2_by_run=[float(v) for v in r2], sd_true=float(y.std()))
json.dump(res, open(sys.argv[1], 'w'), indent=1)
for lab, v in res['models'].items():
    print(f"{lab:42s} {v['kind']:9s} n={v['n']} runs={v['n_runs']} R2_Mg={v['R2_MgSO4']:.3f}")
print('skipped', skipped)
