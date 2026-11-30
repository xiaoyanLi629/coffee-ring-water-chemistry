#!/usr/bin/env python
"""Independent re-check of the revision data preparation (read only; nothing is written).

Parts (default: all):
  S  cache/splits/session_dev5.json against the metadata, session5.json and protocol section 2
  P  cache/phases/<tag>_fold<k>.json refitted from cache/phase_feats_v2 on the training droplets of each fold only,
     with own code (not prep_phases), plus a fresh feature recomputation of --n random droplets
  T  cache/targets_z3 / z5 against revision/droplet_mask/e2e_targets_v2 (and masks_v2); salt recomputed for --n droplets
  I  cache/crystal_inputs identical to the zero-shot instance masks of the shared machine (skipped where those do not exist)
usage (project root):  OMP_NUM_THREADS=4 python scripts/rev/prep_check.py [--parts SPTI] [--n 20]
"""
import argparse
import csv
import filecmp
import json
import os
import random
import sys
from collections import Counter
from pathlib import Path

os.environ['OMP_NUM_THREADS'] = '4'   # part P: the thread count the centroid files were fitted with (k-means depends on it)

import cv2
import numpy as np
from scipy import ndimage as ndi

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / 'src')); sys.path.insert(0, str(ROOT / 'scripts')); sys.path.insert(0, str(ROOT / 'scripts/rev'))
ELEMENTS = ['C', 'Ca', 'Cl', 'Mg', 'Na', 'O', 'S']
METAS = [str(Path(os.environ.get('COFFEE_DATASET_ROOT') or Path(os.environ.get('COFFEE_ROOT') or Path(__file__).resolve().parents[4]).parent / 'CoffeeRing_Crystallization_Dataset') / 'metadata/samples.csv')]
SPLITS = {'recipe': 'data/splits/cv5_seed2026.json', 'session': 'data/splits/session5.json',
          'sessiondev': 'cache/splits/session_dev5.json'}
DEV_DAYS = ['2021-08-15', '2021-08-16', '2021-08-19', '2021-08-23', '2021-08-24']
V2 = ROOT.parent / 'droplet_mask/e2e_targets_v2'
MASKS = ROOT.parent / 'droplet_mask/masks_v2'


def name_of(t, s, r):
    return f'Table_{t}__Sample_{s}__{r}_rep'


def droplets():
    """All (table, sample, replicate) of the data directory."""
    out = []
    for p in ROOT.glob('data/Table_*/Sample_*/*_rep'):
        t, s, r = p.parts[-3:]
        out.append((int(t.split('_')[1]), int(s.split('_')[1]), int(r.split('_')[0])))
    return sorted(out)


def expand(keys, universe):
    """Droplets named by a list of (table, sample) or (table, sample, replicate) keys."""
    k = {tuple(x) for x in keys}
    return [d for d in universe if d in k or d[:2] in k]


def check_split(universe):
    meta_path = next(p for p in METAS if Path(p).exists())
    rows = list(csv.DictReader(open(meta_path)))
    day = {(int(r['table']), int(r['sample']), int(r['replicate'])): r['sem_date'] for r in rows}
    assert sorted(day) == universe and len(universe) == 625, 'metadata droplets differ from the data directory'
    dev = json.loads((ROOT / SPLITS['sessiondev']).read_text())['folds']
    formal = json.loads((ROOT / SPLITS['session']).read_text())['folds']
    formal_test = {d for f in formal for d in expand(f['test'], universe)}
    formal_days = {day[d] for d in formal_test}
    assert [f['test_days'] for f in dev] == [[d] for d in DEV_DAYS]
    assert not formal_days & set(DEV_DAYS), 'a development day is a formal test day'
    print(f'S: formal session test days {sorted(formal_days)}; development days {DEV_DAYS}; no overlap')
    tables = sorted({d[0] for d in universe})
    for k, f in enumerate(dev):
        tr, va, te = (expand(f[n], universe) for n in ('train', 'val', 'test'))
        assert (len(tr), len(va), len(te)) == tuple(len(f[n]) for n in ('train', 'val', 'test')), 'unknown or duplicated key'
        assert set(te) == {d for d in universe if day[d] == DEV_DAYS[k]}, 'test is not exactly the evaluation day'
        assert not set(te) & formal_test, 'a development droplet is a formal test droplet'
        rtr, rva, rte = ({d[:2] for d in x} for x in (tr, va, te))
        assert not rtr & rva and not rtr & rte and not rva & rte, f'fold {k}: recipe shared between splits'
        used = set(tr) | set(va) | set(te)
        dropped = [d for d in universe if d not in used]
        assert all(d[:2] in rte and day[d] != DEV_DAYS[k] for d in dropped), 'a droplet was dropped without reason'
        assert set(tr) | set(va) == {d for d in universe if d[:2] not in rte}, 'train+val is not every remaining recipe'
        assert len(rva) == max(1, len(rtr | rva) // 10), (len(rva), len(rtr | rva))
        cnt = Counter(d[0] for d in tr)
        assert all(cnt[t] > 0 for t in tables), f'fold {k}: a table is missing from training'
        formal_in_train = sum(d in formal_test for d in tr + va)
        print(f'S: fold {k} {DEV_DAYS[k]}: train {len(tr)} ({len(rtr)} recipes, per table '
              + '/'.join(str(cnt[t]) for t in tables) + f') val {len(va)} ({len(rva)} recipes, tables {sorted({d[0] for d in va})}) '
              f'test {len(te)} (tables {sorted({d[0] for d in te})}) dropped {len(dropped)}; train+val droplets from formal '
              f'test days {formal_in_train}')
    for tag, path in SPLITS.items():
        for k, f in enumerate(json.loads((ROOT / path).read_text())['folds']):
            tr, va, te = (expand(f[n], universe) for n in ('train', 'val', 'test'))
            rtr, rva, rte = ({d[:2] for d in x} for x in (tr, va, te))
            assert tr and va and te and not rtr & rva and not rtr & rte and not rva & rte, (tag, k)
    print('S: all 15 folds of the three splits have no recipe shared between train, val and test')


def check_phases(universe, n):
    from sklearn.cluster import KMeans
    feats = {name_of(*d): dict(np.load(ROOT / 'cache/phase_feats_v2' / f'{name_of(*d)}.npz')) for d in universe}
    i = {e: k for k, e in enumerate(ELEMENTS)}

    def fit(names):
        X = []
        for m in names:
            f = feats[m]
            keep = f['area'] >= 40
            X.append(np.log((f['comp'][keep] + 1e-3) / (f['drop_mean'] + 1e-3)))
        X = np.concatenate(X)
        c = KMeans(3, n_init=10, random_state=0).fit(X).cluster_centers_
        g = int(np.argmax(c[:, i['Ca']] + c[:, i['S']]))
        h = max((j for j in range(3) if j != g), key=lambda j: c[j, i['Cl']] + c[j, i['Na']])
        o = 3 - g - h
        c = c[[g, h, o]]
        lab = ((X[:, None, :] - c[None]) ** 2).sum(-1).argmin(1)
        return np.exp(c).round(4), len(X), X, c, lab

    def path_order(ds):
        """The pooling order of prep_phases.py: droplets sorted by the string Table_t/Sample_s/r_rep."""
        return [name_of(*d) for d in sorted(ds, key=lambda d: f'Table_{d[0]}/Sample_{d[1]}/{d[2]}_rep')]

    worst_same, least_other = 0.0, np.inf
    order_rel, order_lab = [], []
    for tag, path in SPLITS.items():
        for k, fo in enumerate(json.loads((ROOT / path).read_text())['folds']):
            trd, ted = expand(fo['train'], universe), expand(fo['test'], universe)
            assert not set(trd) & set(ted)
            saved = json.loads((ROOT / f'cache/phases/{tag}_fold{k}.json').read_text())
            assert [s.split()[0] for s in saved['names']] == ['gypsum', 'halite', 'other'] and saved['elements'] == ELEMENTS
            cent, num, X, c, lab = fit(path_order(trd))
            diff = float(np.abs(cent - np.array(saved['centroids_enrichment'])).max())
            assert num == saved['n'] and diff < 2e-4, (tag, k, num, saved['n'], diff)
            # control: a fit that also saw the test droplets must give a different file
            other = fit(path_order(set(trd) | set(ted)))[0]
            worst_same = max(worst_same, diff)
            least_other = min(least_other, float(np.abs(other - cent).max()))
            # sensitivity (information): the same training crystals pooled in another droplet order
            c2 = fit(sorted(name_of(*d) for d in trd))[3]
            order_rel.append(float(np.abs(np.exp(c2 - c) - 1).max()))
            order_lab.append(float((((X[:, None, :] - c2[None]) ** 2).sum(-1).argmin(1) != lab).mean()))
    print(f'P: 15 centroid files refitted from training droplets only: crystal counts equal, max |diff| {worst_same:.1e}; '
          f'adding the test droplets would change every file (smallest max |diff| over folds {least_other:.3f})')
    print(f'P: information: pooling the same training droplets in another order moves the centroids by up to '
          f'{max(order_rel):.1%} (median over folds {np.median(order_rel):.1%}) and changes the nearest-centroid label of up to '
          f'{max(order_lab):.2%} of the training crystals (median {np.median(order_lab):.2%})')
    same = sum(np.array_equal(np.load(MASKS / f'{name_of(*d)}.npz')['drop_hull'] > 0, np.load(V2 / f'{name_of(*d)}.npz')[key] > 0)
               for d in universe for key in ('drop', 'drop_hull'))
    assert same == 2 * len(universe)
    print('P: masks_v2 drop_hull equals drop and drop_hull of e2e_targets_v2 on all 625 droplets')
    if n:
        import prep_phases as PP
        rng = random.Random(7)
        worst = 0.0
        for d in rng.sample(universe, n):
            rep = f'Table_{d[0]}/Sample_{d[1]}/{d[2]}_rep'
            new = PP.crystal_features(rep, True)
            old = feats[name_of(*d)]
            for key in ('comp', 'area', 'drop_mean', 'drop_area'):
                assert new[key].shape == old[key].shape, (rep, key)
                worst = max(worst, float(np.abs(new[key] - old[key]).max()) if new[key].size else 0.0)
        assert worst < 1e-5, worst
        print(f'P: features of {n} random droplets recomputed from the images: max |diff| {worst:.1e}')


def zmax(eds, mask):
    """Own implementation of the hot-spot z-score: max over Ca, Cl, Mg, Na, S of (blur 2 - masked background blur 12) / MAD."""
    inner = ndi.binary_erosion(mask, iterations=3)
    w = inner.astype(np.float32)
    out = np.full(mask.shape, -np.inf)
    for e in ('Ca', 'Cl', 'Mg', 'Na', 'S'):
        g = cv2.GaussianBlur(eds[ELEMENTS.index(e)], (0, 0), 2.0)
        r = g - cv2.GaussianBlur(g * w, (0, 0), 12) / (cv2.GaussianBlur(w, (0, 0), 12) + 1e-6)
        v = r[inner]
        scale = np.median(np.abs(v - np.median(v))) * 1.4826 + 1e-4
        out = np.maximum(out, np.where(inner, r / scale, 0))
    return out


def check_targets(universe, n):
    names = [name_of(*d) for d in universe]
    px = {3: 0, 4: 0, 5: 0}
    for T in (3, 5):
        found = sorted(p.stem for p in (ROOT / f'cache/targets_z{T}').glob('*.npz'))
        assert found == sorted(names), (T, len(found))
    for m in names:
        v = dict(np.load(V2 / f'{m}.npz'))
        z = {T: dict(np.load(ROOT / f'cache/targets_z{T}/{m}.npz')) for T in (3, 5)}
        for T, d in z.items():
            assert set(d) == set(v) and all(d[k].shape == v[k].shape and d[k].dtype == v[k].dtype for k in v), (m, T)
            assert all(np.array_equal(d[k], v[k]) for k in ('drop', 'drop_hull', 'phase')), (m, T)
        assert (z[3]['salt'] >= v['salt']).all() and (v['salt'] >= z[5]['salt']).all(), m
        for T, s in ((3, z[3]['salt']), (4, v['salt']), (5, z[5]['salt'])):
            px[T] += int(((s > 127) & (v['drop'] > 0)).sum())
    assert px[3] > px[4] > px[5] > 0
    print(f'T: 625 + 625 files, same keys / shapes / dtypes as v2, drop, drop_hull, phase identical, salt z3 >= v2 >= z5 on '
          f'every pixel; hot-spot pixels z3 {px[3]} z4 {px[4]} z5 {px[5]}')
    if n:
        import crystal_unit_test as CU
        for m in random.Random(11).sample(names, n):
            v = np.load(V2 / f'{m}.npz')
            eds = CU.eds_grid(m.replace('__', '/'), True)
            mask = cv2.resize(v['drop'], (1010, 758), interpolation=cv2.INTER_NEAREST) > 0
            Z = zmax(eds, mask)
            for T, saved in ((3, np.load(ROOT / f'cache/targets_z3/{m}.npz')['salt']), (4, v['salt']),
                             (5, np.load(ROOT / f'cache/targets_z5/{m}.npz')['salt'])):
                s = np.clip((Z - (T - 2)) / 4, 0, 1).astype(np.float32)
                s = (cv2.resize(s, (448, 448), interpolation=cv2.INTER_AREA) * 255).round().astype(np.uint8)
                d = np.abs(s.astype(int) - saved.astype(int))
                assert d.max() <= 1 and (d > 0).mean() < 1e-3, (m, T, int(d.max()), float((d > 0).mean()))
        print(f'T: salt of z3, z4 (v2) and z5 recomputed with own code for {n} random droplets: equal within 1 grey level')


def check_inputs(universe):
    src = Path(os.environ.get('COFFEE_CACHE') or Path(os.environ.get('COFFEE_ROOT') or Path(__file__).resolve().parents[4]) / 'cache')
    for n in ('crystals_cyto3', 'crystals_cpsam'):
        copies = ROOT / 'cache/crystal_inputs' / n
        assert sorted(p.stem for p in copies.glob('*.npz')) == sorted(name_of(*d) for d in universe), n
        if not (src / n).is_dir():
            print(f'I: {n}: 625 copies present; originals not on this machine')
            continue
        bad = [d for d in universe if not filecmp.cmp(src / n / f'{name_of(*d)}.npz', copies / f'{name_of(*d)}.npz', shallow=False)]
        assert not bad, (n, bad[:3])
        print(f'I: {n}: 625 copies byte-identical to {src / n}')


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--parts', default='SPTI')
    ap.add_argument('--n', type=int, default=20, help='droplets recomputed from the images in parts P and T')
    a = ap.parse_args()
    cv2.setNumThreads(4)
    universe = droplets()
    assert len(universe) == 625, len(universe)
    if 'S' in a.parts:
        check_split(universe)
    if 'P' in a.parts:
        check_phases(universe, a.n)
    if 'T' in a.parts:
        check_targets(universe, a.n)
    if 'I' in a.parts:
        check_inputs(universe)
    print('ALL REQUESTED CHECKS PASSED:', a.parts)


if __name__ == '__main__':
    main()
