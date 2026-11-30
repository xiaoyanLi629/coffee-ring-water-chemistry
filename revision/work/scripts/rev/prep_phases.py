#!/usr/bin/env python
"""Crystal phase centroids fitted on the TRAINING droplets of every split fold only (revision protocol D18).

Definition (that of results/crystal_phases_v2.json, reproduced here as a check):
  crystals = merge of contrast-filtered cyto3 + black-hat dark blobs + contrast-filtered cpsam inside the droplet
  (scripts/crystal_unit_test.crystals), measured on the 758x1010 EDS grid in the SEM frame; crystals with >= 40 EDS px
  inside the droplet mask; x = log((crystal mean registered EDS + 1e-3) / (droplet mean + 1e-3));
  KMeans(3, n_init=10, random_state=0). v2 used the Otsu mask of the EDS total signal and ALL 625 droplets, pooled in
  the directory-listing (unsorted glob) order of the feature cache; with that order v2 is reproduced exactly. The pool
  order changes the k-means++ start and, the optimum being flat, the centroids by about 2 %; new fits pool the
  droplets in sorted name order.
New centroids: the droplet mask is revision/droplet_mask/masks_v2 (it restricts the crystals and is the support of the
droplet mean) and only the training droplets of the fold are used (not val, not test).
Clusters are ordered by chemistry alone: gypsum = highest Ca + S, halite = highest Cl + Na of the remaining two, other.

Steps: (1) reproduce v2 from the old-mask feature cache and check this file's feature code against that cache,
(2) features with the new masks -> cache/phase_feats_v2/<droplet>.npz, (3) fit -> cache/phases/<tag>_fold<k>.json
(same keys as v2) and cache/phases/fit_report.json.
The k-means optimum is flat, so the result also depends on the OpenMP thread count (up to about 2 %). With
OMP_NUM_THREADS=4 (the default set here) the 15 saved fold files are reproduced exactly; v2 in directory order is
reproduced exactly when the shell exports OMP_NUM_THREADS=4, and to 6e-4 when it is only set by this script.
The saved files are the artefacts every run reads: do not refit them on another machine.
usage (project root):  OMP_NUM_THREADS=4 python scripts/rev/prep_phases.py [--workers 12] [--check_n 25]
"""
import argparse
import itertools
import json
import os
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

os.environ.setdefault('OMP_NUM_THREADS', '4')      # before numpy / cv2 / sklearn load their thread pools

import cv2
import numpy as np
from scipy import ndimage as ndi

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / 'src')); sys.path.insert(0, str(ROOT / 'scripts'))
from data.constants import ELEMENTS  # noqa: E402
import crystal_unit_test as CU  # noqa: E402

OLD_FEATS = CU.C / 'crystal_feats'                    # old EDS-Otsu masks, read only
FEATS = ROOT / 'cache/phase_feats_v2'                 # new SEM masks
MASKS = ROOT.parent / 'droplet_mask/masks_v2'
OUT = ROOT / 'cache/phases'
SPLITS = {'recipe': 'data/splits/cv5_seed2026.json', 'session': 'data/splits/session5.json',
          'sessiondev': 'cache/splits/session_dev5.json'}
NAMES = ['gypsum (Ca+S)', 'halite (Na+Cl)', 'other']
MIN_AREA = 40


def crystal_features(rep, new_mask):
    """Per-crystal mean EDS and area on the EDS grid, exactly as crystal_unit_test.crystals + crystal_phases.feats,
    with the droplet mask given by masks_v2 (new_mask=True) or by the EDS Otsu mask (False, the old definition)."""
    name = rep.replace('/', '__')
    sem = cv2.imread(str(ROOT / 'data' / rep / 'sem.jpg'), 0).astype(np.float32)
    eds = CU.eds_grid(rep, True)
    size = (sem.shape[1], sem.shape[0])
    if new_mask:
        m448 = (np.load(MASKS / f'{name}.npz')['drop_hull'] > 0).astype(np.uint8)
        mask = cv2.resize(m448, (CU.W, CU.H), interpolation=cv2.INTER_NEAREST) > 0
        dm = cv2.resize(m448, size, interpolation=cv2.INTER_NEAREST) > 0
    else:
        mask = CU.droplet_mask(eds)
        dm = cv2.resize(mask.astype(np.uint8), size, interpolation=cv2.INTER_NEAREST) > 0
    cy = np.load(CU.C / 'crystals_cyto3' / f'{name}.npz')['masks'].astype(np.int32)
    cp = np.load(CU.C / 'crystals_cpsam' / f'{name}.npz')['masks'].astype(np.int32)
    cy = CU.contrast_filter(cy, sem, 1.0)
    cp = CU.contrast_filter(cp, sem, 1.0)
    bh = cv2.morphologyEx(cv2.GaussianBlur(sem, (0, 0), 1.5), cv2.MORPH_BLACKHAT, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (41, 41)))
    dk, _ = ndi.label(bh > bh.mean() + 4 * bh.std())
    sz = np.bincount(dk.ravel()); dk[np.isin(dk, np.where(sz < 80)[0])] = 0
    cy, dk, cp = (np.where(dm, x, 0) for x in (cy, dk, cp))
    lab = CU.add_instances(np.zeros_like(cy), cy)
    lab = CU.add_instances(lab, dk)
    lab = CU.add_instances(lab, cp)
    labg = cv2.resize(lab.astype(np.float32), (CU.W, CU.H), interpolation=cv2.INTER_NEAREST).astype(np.int32)
    labg = np.where(mask, labg, 0)
    ids = np.unique(labg); ids = ids[ids > 0]
    comp = np.stack([ndi.mean(e, labg, ids) for e in eds], 1) if len(ids) else np.zeros((0, 7))
    area = ndi.sum(np.ones((CU.H, CU.W)), labg, ids) if len(ids) else np.zeros(0)
    return dict(comp=comp.astype(np.float32), area=area.astype(np.float32),
                drop_mean=np.array([e[mask].mean() for e in eds], np.float32), drop_area=np.float32(mask.sum()))


def save_new(rep):
    name = rep.replace('/', '__'); f = FEATS / f'{name}.npz'
    if not f.exists():
        d = crystal_features(rep, True)
        tmp = FEATS / f'{name}.{os.getpid()}.tmp.npz'
        np.savez(tmp, **d)
        os.replace(tmp, f)
    return name


def check_old(rep):
    """Max absolute difference between this file's old-mask features and the existing crystal_feats cache."""
    d = crystal_features(rep, False)
    z = np.load(OLD_FEATS / f"{rep.replace('/', '__')}.npz")
    out = []
    for k in ('comp', 'area', 'drop_mean'):
        out.append(float(np.abs(d[k] - z[k]).max()) if d[k].shape == z[k].shape and d[k].size else (0.0 if d[k].shape == z[k].shape else np.inf))
    return rep, out


def _init():
    cv2.setNumThreads(1)


def enrichment(f):
    keep = f['area'] >= MIN_AREA
    return np.log((f['comp'][keep] + 1e-3) / (f['drop_mean'] + 1e-3))


def load_dir(d, names):
    return {n: dict(np.load(d / f'{n}.npz')) for n in names}


def kmeans3(X, n_init=10, seed=0):
    from sklearn.cluster import KMeans
    km = KMeans(3, n_init=n_init, random_state=seed).fit(X)
    return km.cluster_centers_, float(km.inertia_ / len(X))


def order(cent):
    """Permutation (gypsum, halite, other) decided from the chemistry of the centroids only."""
    i = {e: k for k, e in enumerate(ELEMENTS)}
    gyp = int(np.argmax(cent[:, i['Ca']] + cent[:, i['S']]))
    rest = [k for k in range(3) if k != gyp]
    hal = max(rest, key=lambda k: cent[k, i['Cl']] + cent[k, i['Na']])
    oth = [k for k in rest if k != hal][0]
    return [gyp, hal, oth]


def looks_right(cent):
    """Sanity bounds on ordered log-centroids: gypsum Ca, S enriched; halite Cl, Na enriched; other nothing enriched."""
    e = np.exp(cent); i = {x: k for k, x in enumerate(ELEMENTS)}
    return bool(e[0, i['Ca']] > 1.5 and e[0, i['S']] > 1.5 and e[1, i['Cl']] > 1.5 and e[1, i['Na']] > 1.3 and e[2].max() < 1.3)


def nearest(X, cent):
    return ((X[:, None, :] - cent[None]) ** 2).sum(-1).argmin(1)


def in_keys(name, keys):
    t, s, r = name.split('__')
    t, s, r = int(t.split('_')[1]), int(s.split('_')[1]), int(r.split('_')[0])
    return (t, s) in keys or (t, s, r) in keys


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--workers', type=int, default=12)
    ap.add_argument('--check_n', type=int, default=25, help='droplets for the old-mask feature check (0 = skip, 625 = all)')
    a = ap.parse_args()
    os.environ['OMP_NUM_THREADS'] = '1'
    reps = sorted(str(p.relative_to(ROOT / 'data')) for p in ROOT.glob('data/Table_*/Sample_*/*_rep'))
    names = [r.replace('/', '__') for r in reps]
    assert len(reps) == 625, len(reps)
    OUT.mkdir(parents=True, exist_ok=True); FEATS.mkdir(parents=True, exist_ok=True)
    report = dict(elements=ELEMENTS, min_area=MIN_AREA, kmeans='KMeans(3, n_init=10, random_state=0)')

    # (1a) reproduce v2: all 625 droplets, old masks. Exact with the unsorted directory order of the cache.
    v2 = json.loads((ROOT / 'results/crystal_phases_v2.json').read_text())
    ref = np.array(v2['centroids_enrichment'])
    listed = [p.stem for p in OLD_FEATS.glob('*.npz')]
    old = load_dir(OLD_FEATS, listed)
    rep_v2 = {}
    for label, seq in (('directory_order', listed), ('sorted_order', sorted(listed))):
        X = np.concatenate([enrichment(old[n]) for n in seq])
        cent, inertia = kmeans3(X)
        p = min(itertools.permutations(range(3)), key=lambda q: ((cent[list(q)] - np.log(ref)) ** 2).sum())
        got = np.exp(cent[list(p)]).round(4)
        assert order(cent) == list(p), 'chemistry-based ordering disagrees with the v2 order'
        rep_v2[label] = dict(n=int(len(X)), n_v2=v2['n'], max_abs_diff=float(np.abs(got - ref).max()),
                             max_rel_diff=float(np.abs(got / ref - 1).max()), inertia_per_crystal=inertia, centroids=got.tolist())
        print(f"v2 reproduction ({label}): n={len(X)} (v2 {v2['n']}), max |diff| {rep_v2[label]['max_abs_diff']:.2e}, "
              f"max rel diff {rep_v2[label]['max_rel_diff']:.2e}")
        assert len(X) == v2['n'] and rep_v2[label]['max_rel_diff'] < 0.03, 'v2 centroids not reproduced'
    report['reproduce_v2'] = rep_v2

    with ProcessPoolExecutor(a.workers, initializer=_init) as ex:
        # (1b) this file's feature code with the old masks against the existing cache
        if a.check_n:
            sub = reps[::max(1, len(reps) // a.check_n)][:a.check_n]
            res = list(ex.map(check_old, sub))
            worst = np.max([r[1] for r in res], 0)
            report['old_mask_feature_check'] = dict(n_droplets=len(res), max_abs_diff_comp=float(worst[0]),
                                                    max_abs_diff_area=float(worst[1]), max_abs_diff_drop_mean=float(worst[2]))
            print('old-mask feature check', report['old_mask_feature_check'])
            assert worst.max() < 1e-5, 'feature code does not reproduce the old cache'
        # (2) new masks
        done = list(ex.map(save_new, reps, chunksize=1))
    assert len(done) == 625
    new = load_dir(FEATS, names)
    Xn = {n: enrichment(new[n]) for n in names}
    allX = np.concatenate([Xn[n] for n in names])
    c_all, _ = kmeans3(allX); c_all = c_all[order(c_all)]
    # variant for information: old crystals, only the droplet mean replaced by the new-mask mean
    Xd = np.concatenate([np.log((old[n]['comp'][old[n]['area'] >= MIN_AREA] + 1e-3) / (new[n]['drop_mean'] + 1e-3)) for n in names])
    c_den, _ = kmeans3(Xd); c_den = c_den[order(c_den)]
    report['all_droplets_new_mask_information_only'] = dict(n=int(len(allX)), centroids=np.exp(c_all).round(4).tolist())
    report['all_droplets_old_crystals_new_denominator_information_only'] = dict(n=int(len(Xd)), centroids=np.exp(c_den).round(4).tolist())
    print('all droplets, new masks: n=%d\n' % len(allX), np.exp(c_all).round(3))

    # (3) per fold, training droplets only
    report['folds'] = {}
    for tag, path in SPLITS.items():
        folds = json.loads((ROOT / path).read_text())['folds']
        for k, fo in enumerate(folds):
            keys = {s: {tuple(x) for x in fo[s]} for s in ('train', 'val', 'test')}
            sel = {s: [n for n in names if in_keys(n, keys[s])] for s in keys}
            rec = {s: {tuple(n.split('__')[:2]) for n in sel[s]} for s in sel}
            assert sel['train'] and not rec['train'] & rec['test'] and not rec['train'] & rec['val'], (tag, k)
            Xtr = np.concatenate([Xn[n] for n in sel['train']])
            cent, inertia = kmeans3(Xtr)
            cent = cent[order(cent)]
            ok = looks_right(cent)
            # robustness: many more initialisations, and what adding the val droplets would change (neither is used)
            c50, in50 = kmeans3(Xtr, n_init=50, seed=1); c50 = c50[order(c50)]
            ctv, _ = kmeans3(np.concatenate([Xn[n] for n in sel['train'] + sel['val']])); ctv = ctv[order(ctv)]
            lab = nearest(Xtr, cent)
            info = dict(split=path, n_droplets=len(sel['train']), n_crystals=int(len(Xtr)),
                        share_gypsum_halite_other=(np.bincount(lab, minlength=3) / len(Xtr)).round(4).tolist(),
                        passes_chemistry_bounds=ok, inertia_per_crystal=inertia, inertia_per_crystal_n_init50=in50,
                        max_rel_diff_vs_n_init50=float(np.abs(np.exp(c50 - cent) - 1).max()),
                        max_rel_diff_vs_train_plus_val=float(np.abs(np.exp(ctv - cent) - 1).max()),
                        max_rel_diff_vs_all_new_mask=float(np.abs(np.exp(cent - c_all) - 1).max()),
                        max_rel_diff_vs_v2=float(np.abs(np.exp(cent) / ref - 1).max()),
                        labels_changed_vs_v2_on_all_new_mask_crystals=float((nearest(allX, cent) != nearest(allX, np.log(ref))).mean()),
                        centroids=np.exp(cent).round(4).tolist())
            report['folds'][f'{tag}_fold{k}'] = info
            out = dict(k=3, names=NAMES, elements=ELEMENTS, centroids_enrichment=np.exp(cent).round(4).tolist(),
                       fit_on=f'crystals >= {MIN_AREA} EDS px; training droplets only of {path} fold {k}; droplet masks revision/droplet_mask/masks_v2',
                       n=int(len(Xtr)))
            (OUT / f'{tag}_fold{k}.json').write_text(json.dumps(out, indent=1))
            print(f"{tag:10s} fold{k}: droplets {len(sel['train'])} crystals {len(Xtr)} share {info['share_gypsum_halite_other']} ok={ok} "
                  f"rel diff n_init50 {info['max_rel_diff_vs_n_init50']:.4f} +val {info['max_rel_diff_vs_train_plus_val']:.4f} "
                  f"all {info['max_rel_diff_vs_all_new_mask']:.4f} v2 {info['max_rel_diff_vs_v2']:.4f}")
            print(np.exp(cent).round(3))
    (OUT / 'fit_report.json').write_text(json.dumps(report, indent=1))
    bad = [k for k, v in report['folds'].items() if not v['passes_chemistry_bounds']]
    print('folds failing the chemistry bounds:', bad or 'none')


if __name__ == '__main__':
    main()
