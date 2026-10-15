"""Pool ablation runs over seeds: per metric, mean of per-seed fold-means, and min-max over seeds.
usage: abl_pool.py   (groups hard-coded)"""
import json, numpy as np
from pathlib import Path
R = Path('results/cv5')
G = {'v5': ['e2e_v10'] + [f'e2e_v10_s{s}' for s in range(1, 5)]}
for a in ["conconly", "nomap", "nocrystal", "noradial", "fixeddisk", "cellpose", "noinit", "conconly_init", "nomap_init", 'iters1', 'meanpool', 'noconcept', 'nosem', 'nostats']:
    G[a] = [f'abl10_{a}'] + [f'abl10_{a}_s{s}' for s in range(1, 5)]   # seeds with all 5 folds done are used
def load(run):
    M = []
    for f in range(5):
        p = R / run / f'fold{f}' / 'metrics.json'
        if not p.exists(): return None
        m = json.loads(p.read_text()); q = p.with_name('metrics_eval.json')
        if q.exists():
            e = json.loads(q.read_text())
            for k in ('region_iou', 'region_comp_r'):
                if e.get(k): m[k] = e[k]
        M.append(m)
    return M
F = {'R2': lambda m: m['R2'],
     'R2_NaHCO3': lambda m: (m['R2_el']['C'] + m['R2_el']['Na']) / 2,
     'R2_CaCl2': lambda m: (m['R2_el']['Ca'] + m['R2_el']['Cl']) / 2,
     'R2_MgSO4': lambda m: (m['R2_el']['Mg'] + m['R2_el']['S']) / 2,
     'drop_iou': lambda m: m['drop_iou'], 'map_r_s4': lambda m: m['img_r']['s4'], 'map_r_in4': lambda m: m.get('img_r_in4_mean'),
     'seed_R': lambda m: m.get('seed_recall'), 'seed_P': lambda m: m.get('seed_precision'),
     'iou_grown': lambda m: (m.get('region_iou') or {}).get('grown'), 'comp_r_grown': lambda m: (m.get('region_comp_r') or {}).get('grown'),
     'area_r': lambda m: (m.get('region_comp_r') or {}).get('area_r'), 'phase_bacc': lambda m: m.get('phase_bacc')}
out = {}
for g, runs in G.items():
    S = [M for M in (load(r) for r in runs) if M]
    row = {'n_seeds': len(S), 'per_seed_R2': [round(float(np.mean([m['R2'] for m in M])), 4) for M in S]}
    for k, fn in F.items():
        v = []
        for M in S:
            x = [fn(m) for m in M]; x = [t for t in x if t is not None and not (isinstance(t, float) and np.isnan(t))]
            if x: v.append(np.mean(x))
        row[k] = [round(float(np.mean(v)), 4), round(float(min(v)), 4), round(float(max(v)), 4)] if v else None
    out[g] = row
    print(f"{g:10s} n={len(S)} " + ' '.join(f"{k}={row[k][0]:.3f}" for k in F if row[k]))
json.dump(out, open('results/cv5/ablation_pooled.json', 'w'), indent=1)


# paired bootstrap over recipes: CI of the R2 difference (setting - v5), each side = mean over its seeds of the 5-fold mean R2
def preds(run):
    out = []
    for f in range(5):
        p = R / run / f'fold{f}' / 'pred_test.npz'
        if not p.exists(): return None
        z = np.load(p); o = np.argsort(z['sample_ids']); out.append((z['pred'][o], z['target'][o], z['sample_ids'][o]))
    return out


def boot_delta(g, B=1000, seed=0):
    A = [x for x in (preds(r) for r in G['v5']) if x]; S = [x for x in (preds(r) for r in G[g]) if x]
    if not A or not S: return None
    rng = np.random.default_rng(seed)
    recs = [np.array(['_'.join(s.split('_')[:2]) for s in A[0][f][2]]) for f in range(5)]
    ur = [np.unique(r) for r in recs]
    def score(runs, idx):
        return np.mean([np.mean([1 - ((run[f][0][idx[f]] - run[f][1][idx[f]]) ** 2).sum(0).__truediv__(((run[f][1][idx[f]] - run[f][1][idx[f]].mean(0)) ** 2).sum(0)) for f in range(5)], axis=0).mean() for run in runs])
    full = [np.arange(len(recs[f])) for f in range(5)]
    d0 = score(S, full) - score(A, full); ds = []
    for _ in range(B):
        idx = []
        for f in range(5):
            pick = rng.choice(ur[f], len(ur[f]), replace=True)
            idx.append(np.concatenate([np.where(recs[f] == r)[0] for r in pick]))
        ds.append(score(S, idx) - score(A, idx))
    lo, hi = np.percentile(ds, [2.5, 97.5])
    return dict(delta=round(float(d0), 4), ci95=[round(float(lo), 4), round(float(hi), 4)], p_le0=float(np.mean(np.array(ds) <= 0)))


if __name__ == '__main__' or True:
    for g in G:
        if g == 'v5': continue
        bd = boot_delta(g)
        if bd: out[g]['delta_vs_v5'] = bd; print(f'{g:10s} dR2={bd["delta"]:+.3f} 95% CI [{bd["ci95"][0]:+.3f}, {bd["ci95"][1]:+.3f}]')
    json.dump(out, open('results/cv5/ablation_pooled.json', 'w'), indent=1)
