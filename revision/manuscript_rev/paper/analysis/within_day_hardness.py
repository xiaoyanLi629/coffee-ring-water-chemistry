#!/usr/bin/env python
"""Post hoc re-analyses added during the revision (second editing round, 2026-11-30). CPU only, reads prediction files.

1. NaHCO3 accuracy within imaging days, restricted to the days that contain two NaHCO3 levels. The earlier within-day R2
   (eval_day.within_day) summed squared errors over all 625 droplets but the within-day variation only exists on those
   days, so it was not a within-day measure. Here both sums run over the droplets of the two-level days (and per day).
   The image-free imaging-day predictor of eval_day is scored on the same droplets.
2. Hardness baselines without images, recipe split: always 'very hard', and the training-set mean of Ca and Mg.

usage (cwd = revision/work): python scripts/rev_ms/within_day_hardness.py out.json
"""
import argparse, json, sys
import numpy as np
sys.dont_write_bytecode = True
sys.path.insert(0, 'scripts/rev')
from eval_common import ROOT, SALTS, ELEMENTS, Meta, Split
from eval_config import add_args, from_args
from eval_secondary import collect

ap = argparse.ArgumentParser(); add_args(ap)
args = ap.parse_args([])
cfg, results, out = from_args(args, ROOT)
meta = Meta(cfg['meta']); split = Split('recipe', cfg['splits']['recipe'], meta)
skipped = []
G = collect(cfg, results, 'recipe', split, meta, skipped)
res = dict(note='post hoc; recipe split; per run, then mean over runs', skipped=skipped, models={})
first = next(iter(G.values()))[1]
ids0 = first.pooled()[0]; day = meta.col(ids0, 'sem_date'); y0 = first.pooled()[2][:, 0]
two_days = [str(d) for d in sorted(set(day)) if len(np.unique(y0[day == d])) > 1]
two = np.isin(day, two_days)
den = {d: float(((y0[day == d] - y0[day == d].mean()) ** 2).sum()) for d in two_days}
res.update(two_level_days=two_days, n_two=int(two.sum()), n_all=int(len(two)), n_by_day={d: int((day == d).sum()) for d in two_days},
           share_of_within_day_variation={d: den[d] / sum(den.values()) for d in two_days})
for lab, (kind, g) in G.items():
    ids, P, Y = g.pooled(); assert (ids == ids0).all()
    e = P[:, :, 0] - Y[None, :, 0]
    r = dict(kind=kind, n_runs=int(P.shape[0]))
    r['R2_two'] = float((1 - (e[:, two] ** 2).sum(1) / sum(den.values())).mean())
    r['MAE_two'] = float(np.abs(e[:, two]).mean(1).mean())
    r['MAE_one'] = float(np.abs(e[:, ~two]).mean(1).mean())
    r['reported_before'] = float((1 - (e ** 2).sum(1) / sum(den.values())).mean())
    r['share_SSE_on_one_level_days'] = float(((e[:, ~two] ** 2).sum(1) / (e ** 2).sum(1)).mean())
    r['by_day'] = {d: dict(R2=float((1 - (e[:, day == d] ** 2).sum(1) / den[d]).mean()), MAE=float(np.abs(e[:, day == d]).mean(1).mean())) for d in two_days}
    res['models'][lab] = r
# image-free day predictor: mean NaHCO3 of the fold's training droplets of the same day (training mean if the day is absent)
pred, truth, tid = [], [], []
for f in split.folds:
    s = meta.salts(f['train'])[:, 0]; k = meta.col(f['train'], 'sem_date'); tk = meta.col(f['test'], 'sem_date')
    pred.append(np.array([s[k == v].mean() if (k == v).any() else s.mean() for v in tk])); truth.append(meta.salts(f['test'])[:, 0]); tid.append(np.array(f['test']))
tid = np.concatenate(tid); pos = {str(i): j for j, i in enumerate(tid)}; assert len(pos) == len(ids0)
o = np.array([pos[str(i)] for i in ids0])
pred = np.concatenate(pred)[o]; truth = np.concatenate(truth)[o]; e = pred - truth
assert np.abs(truth - y0).max() < 1e-4
res['day_predictor'] = dict(R2_two=float(1 - (e[two] ** 2).sum() / sum(den.values())), MAE_two=float(np.abs(e[two]).mean()), MAE_one=float(np.abs(e[~two]).mean()),
                            max_abs_error_one=float(np.abs(e[~two]).max()),
                            by_day={d: dict(R2=float(1 - (e[day == d] ** 2).sum() / den[d]), MAE=float(np.abs(e[day == d]).mean())) for d in two_days})

# hardness, mg/L CaCO3 = 100.09 (Ca + Mg) mM; USGS classes
def hard(y): return 100.09 * (y[..., ELEMENTS.index('Ca')] + y[..., ELEMENTS.index('Mg')])
edges = [60, 120, 180]
vh, mae, acc, w1, ours = [], [], [], [], {}
for kf, f in enumerate(split.folds):
    Yt = first.Y[kf][:, 3:]; tr = meta.rows
    ht = hard(Yt); cls = np.digitize(ht, edges)
    Ytr = np.array([[float(meta.rows[str(i)][f'{x}_mM']) for x in ELEMENTS] for i in f['train']])
    hp = hard(Ytr.mean(0)[None])[0]
    vh.append((cls == 3).mean()); mae.append(np.abs(hp - ht).mean()); acc.append((np.digitize(hp, edges) == cls).mean()); w1.append((np.abs(2 - cls) <= 1).mean())
allh = hard(first.pooled()[2][:, 3:]); cls = np.digitize(allh, edges)
res['hardness'] = dict(class_share={n: float((cls == i).mean()) for i, n in enumerate(['soft', 'moderately hard', 'hard', 'very hard'])},
                       always_very_hard_accuracy=float(np.mean(vh)), mean_predictor_MAE=float(np.mean(mae)), mean_predictor_accuracy=float(np.mean(acc)),
                       always_hard_within_one=float(np.mean(w1)))
for lab in ('Ours (single model)', 'Ours, 7-run ensemble'):
    ids, P, Y = G[lab][1].pooled()
    hp, ht = hard(P[:, :, 3:]), hard(Y[:, 3:])[None]
    res['hardness'][lab] = dict(MAE=float(np.abs(hp - ht).mean(1).mean()), accuracy=float((np.digitize(hp, edges) == np.digitize(ht, edges)).mean(1).mean()))
json.dump(res, open(sys.argv[1], 'w'), indent=1)
m = res['models']
for lab in m:
    x = m[lab]
    print(f"{lab:40s} R2two {x['R2_two']:.3f} MAEtwo {x['MAE_two']:.3f} before {x['reported_before']:.3f}", {d: (round(v['R2'], 2), round(v['MAE'], 3)) for d, v in x['by_day'].items()})
print({k: v for k, v in res.items() if k != 'models'})
