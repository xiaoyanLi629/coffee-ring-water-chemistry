#!/usr/bin/env python
"""Crystal phases from registered EDS, and whether phase statistics carry concentration information.

1. For every droplet: merged crystal instances (crystal_unit_test.crystals), per-crystal features on the
   EDS grid in the SEM frame: mean registered EDS per element, area, SEM brightness, radial position.
   Cached to $COFFEE_CACHE/crystal_feats/<droplet>.npz
2. Pool crystals (EDS area >= 6 px), composition = log enrichment vs the droplet mean, KMeans into k phases.
3. Per droplet: area fraction of each phase + phase mean radial position; film (non-crystal) mean EDS.
4. Recipe-grouped 5-fold CV (same splits as the models), ridge regression to the 7 concentrations:
     A  droplet mean EDS (7 numbers)          -- simplest summary
     B  A + phase statistics                   -- does crystal structure add information?
     C  phase statistics only
Writes results/crystal_phases.json and results/figs/crystal_phases.png.
"""
import os
import json, sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
import cv2, numpy as np
from scipy import ndimage as ndi

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'src')); sys.path.insert(0, str(ROOT / 'scripts'))
from data.constants import ELEMENTS  # noqa
from data.dataset import load_recipes, concentrations_from_recipe  # noqa
import crystal_unit_test as CU  # noqa
FE = Path(os.environ.get('COFFEE_CACHE') or Path(os.environ.get('COFFEE_ROOT') or Path(__file__).resolve().parents[3]) / 'cache') / 'crystal_feats'; FE.mkdir(parents=True, exist_ok=True)
K = 5


def feats(rep):
    name = rep.replace('/', '__'); f = FE / f'{name}.npz'
    if f.exists():
        return rep
    try:
        sem, cy, dk, cp, lab = CU.crystals(rep)
    except FileNotFoundError:
        return None
    H, W = CU.H, CU.W
    labg = cv2.resize(lab.astype(np.float32), (W, H), interpolation=cv2.INTER_NEAREST).astype(np.int32)
    eds = CU.eds_grid(rep, True)
    mask = CU.droplet_mask(eds)
    labg = np.where(mask, labg, 0)
    ids = np.unique(labg); ids = ids[ids > 0]
    semg = cv2.resize(sem, (W, H), interpolation=cv2.INTER_AREA)
    yy, xx = np.nonzero(mask); cy0, cx0 = yy.mean(), xx.mean(); rad = np.sqrt(mask.sum() / np.pi)
    Y, X = np.mgrid[0:H, 0:W]
    comp = np.stack([ndi.mean(e, labg, ids) for e in eds], 1) if len(ids) else np.zeros((0, 7))
    area = ndi.sum(np.ones((H, W)), labg, ids) if len(ids) else np.zeros(0)
    bright = ndi.mean(semg, labg, ids) if len(ids) else np.zeros(0)
    r = np.hypot(ndi.mean(Y, labg, ids) - cy0, ndi.mean(X, labg, ids) - cx0) / rad if len(ids) else np.zeros(0)
    film = (labg == 0) & mask
    np.savez(f, comp=comp.astype(np.float32), area=area.astype(np.float32), bright=bright.astype(np.float32), r=r.astype(np.float32),
             drop_mean=np.array([e[mask].mean() for e in eds], np.float32), film_mean=np.array([e[film].mean() for e in eds], np.float32),
             drop_area=np.float32(mask.sum()))
    return rep


def main():
    reps = [h.stem.replace('__', '/') for h in sorted((CU.C / 'crystals_cyto3').glob('*.npz')) if (CU.C / 'crystals_cpsam' / h.name).exists()]
    with ProcessPoolExecutor(24) as ex:
        reps = [r for r in ex.map(feats, reps) if r is not None]
    D = {r: dict(np.load(FE / f"{r.replace('/', '__')}.npz")) for r in reps}
    # pooled crystals
    X, owner = [], []
    for r, d in D.items():
        keep = d['area'] >= 6
        enr = np.log((d['comp'][keep] + 1e-3) / (d['drop_mean'] + 1e-3))
        X.append(enr); owner += [r] * keep.sum()
    X = np.concatenate(X); owner = np.array(owner)
    from sklearn.cluster import KMeans
    km = KMeans(K, n_init=10, random_state=0).fit(X)
    cent = km.cluster_centers_
    print('crystals used:', len(X))
    for k in range(K):
        print(f'phase {k}: n={int((km.labels_ == k).sum())}  enrichment ' + ' '.join(f'{e}:{np.exp(cent[k, i]):.2f}' for i, e in enumerate(ELEMENTS)))
    # per-droplet features
    df = load_recipes(ROOT / 'data').set_index(['Table', 'Sample_ID'])
    rows = []
    for r, d in D.items():
        keep = d['area'] >= 6
        lab = km.labels_[owner == r] if keep.sum() else np.zeros(0, int)
        a = d['area'][keep]; rr = d['r'][keep]
        frac = [a[lab == k].sum() / d['drop_area'] for k in range(K)]
        rpos = [float(np.average(rr[lab == k], weights=a[lab == k])) if (lab == k).any() else 1.0 for k in range(K)]
        t, s = int(r.split('/')[0].split('_')[1]), int(r.split('/')[1].split('_')[1])
        rows.append(dict(rep=r, recipe=(t, s), mean=d['drop_mean'], film=d['film_mean'], phase=np.array(frac + rpos),
                         conc=np.array(concentrations_from_recipe(df.loc[(t, s)]))))
    sp = json.loads((ROOT / 'data/splits/cv5_seed2026.json').read_text())['folds']
    from sklearn.linear_model import RidgeCV
    from sklearn.preprocessing import StandardScaler
    from sklearn.pipeline import make_pipeline
    def cv(fn):
        r2 = []
        for fo in sp:
            te = {tuple(x) for x in fo['test']}
            tr = [x for x in rows if x['recipe'] not in te]; ts = [x for x in rows if x['recipe'] in te]
            Xtr = np.stack([fn(x) for x in tr]); Xts = np.stack([fn(x) for x in ts])
            ytr = np.stack([x['conc'] for x in tr]); yts = np.stack([x['conc'] for x in ts])
            m = make_pipeline(StandardScaler(), RidgeCV(alphas=np.logspace(-3, 3, 13))).fit(Xtr, ytr)
            p = m.predict(Xts)
            r2.append(np.mean([1 - ((yts[:, j] - p[:, j]) ** 2).sum() / ((yts[:, j] - yts[:, j].mean()) ** 2).sum() for j in range(7)]))
        return float(np.mean(r2)), [round(float(v), 3) for v in r2]
    res = {'A_mean_eds': cv(lambda x: x['mean']),
           'A2_mean_plus_film': cv(lambda x: np.r_[x['mean'], x['film']]),
           'B_mean_plus_phases': cv(lambda x: np.r_[x['mean'], x['film'], x['phase']]),
           'C_phases_only': cv(lambda x: x['phase'])}
    for k, v in res.items(): print(f'{k:22s} mean R2 {v[0]:.3f}  folds {v[1]}')
    out = dict(k=K, centroids_enrichment=np.exp(cent).round(3).tolist(), sizes=np.bincount(km.labels_).tolist(), elements=ELEMENTS,
               n_crystals=int(len(X)), n_droplets=len(rows), regression=res)
    (ROOT / 'results/crystal_phases.json').write_text(json.dumps(out, indent=1))
    # figure: phase centroid heatmap
    import matplotlib; matplotlib.use('Agg'); import matplotlib.pyplot as plt
    fig, ax = plt.subplots(figsize=(6, 2.8))
    im = ax.imshow(cent, cmap='RdBu_r', vmin=-1.5, vmax=1.5)
    ax.set_xticks(range(7)); ax.set_xticklabels(ELEMENTS); ax.set_yticks(range(K)); ax.set_yticklabels([f'phase {k} (n={s})' for k, s in enumerate(np.bincount(km.labels_))], fontsize=7)
    plt.colorbar(im, label='log enrichment vs droplet mean'); plt.tight_layout(); plt.savefig(ROOT / 'results/figs/crystal_phases.png', dpi=150)


if __name__ == '__main__':
    main()
