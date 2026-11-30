#!/usr/bin/env python
"""Check warm-up seed caches cache/crystal_ds3/<tag>_res<res>_fold<k> (read only; nothing is written).

Every requested cache: meta.json + 625 files, build.json matches the current checkpoint and centroid file of that fold,
every file has the arrays / dtypes of the old format and ids that occur in lab448.
--maps DIR (npz files maps_<tag>_fold<k>.npz written with --save_maps): labels recomputed from the predicted maps, the
stored composition and cache/phases/<tag>_fold<k>.json (control: the global v2 centroids give different labels).
Recipe split at 448 on the shared machine only: the TEST droplets of fold k are compared with the old cache, whose files for these
droplets were made from the predictions of the same checkpoint (zero-shot instances, mask and processing identical).
usage (project root):  python scripts/rev/prep_check_seeds.py --tag recipe --res 448 [--folds 01234] [--maps DIR]
"""
import os
import argparse
import hashlib
import json
import sys
from pathlib import Path

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / 'src')); sys.path.insert(0, str(ROOT / 'scripts')); sys.path.insert(0, str(ROOT / 'scripts/rev'))
import crystal_dataset as CD  # noqa: E402
import crystal_unit_test as CU  # noqa: E402
import prep_crystal_seeds as S  # noqa: E402

OLD = Path(os.environ.get('COFFEE_CACHE') or Path(os.environ.get('COFFEE_ROOT') or Path(__file__).resolve().parents[4]) / 'cache') / 'crystal_ds3'
DTYPES = dict(patches='uint8', feats='float32', label='int16', comp='float32', ids='int32', lab448='int32')


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--tag', default='recipe'); ap.add_argument('--res', type=int, default=448)
    ap.add_argument('--folds', default='01234'); ap.add_argument('--maps', default=None)
    a = ap.parse_args()
    names = sorted('__'.join(p.parts[-3:]) for p in ROOT.glob('data/Table_*/Sample_*/*_rep'))
    assert len(names) == 625
    v2 = np.log(np.array(json.loads((ROOT / 'results/crystal_phases_v2.json').read_text())['centroids_enrichment']))
    for k in (int(c) for c in a.folds):
        d = ROOT / f'cache/crystal_ds3/{a.tag}_res{a.res}_fold{k}'
        meta, build = json.loads((d / 'meta.json').read_text()), json.loads((d / 'build.json').read_text())
        assert sorted(p.stem for p in d.glob('*.npz')) == names and meta['n_droplets'] == 625 and meta['droplets'] == 'all'
        ck = ROOT / S.default_ckpt(a.tag, a.res, k)
        ph = ROOT / f'cache/phases/{a.tag}_fold{k}.json'
        assert build['ckpt'] == S.default_ckpt(a.tag, a.res, k) and build['ckpt_md5'] == S.md5(ck) and build['phases_md5'] == S.md5(ph)
        assert (build['tag'], build['res'], build['fold']) == (a.tag, a.res, k)
        cent = np.log(np.array(json.loads(ph.read_text())['centroids_enrichment']))
        cache = {}
        tot = empty = 0
        for n in names:
            with np.load(d / f'{n}.npz') as z:
                x = {key: z[key] for key in z.files}
            assert {key: str(v.dtype) for key, v in x.items()} == DTYPES, n
            m = len(x['ids'])
            assert x['patches'].shape == (m, 2, 64, 64) and x['feats'].shape == (m, 5) and x['comp'].shape == (m, 7) and len(x['label']) == m
            assert x['lab448'].shape == (448, 448) and np.isin(np.unique(x['lab448'])[1:], x['ids']).all() and np.isfinite(x['feats']).all()
            assert x['label'].min(initial=0) >= -1 and x['label'].max(initial=0) <= 2
            cache[n] = x; tot += m; empty += m == 0
        assert tot == meta['n_crystals']
        print(f'fold {k}: 625 files complete, checkpoint and centroid md5 match, {tot} crystals, {empty} droplets without crystal')
        te = {tuple(x) for x in json.loads((ROOT / S.SPLITS[a.tag]).read_text())['folds'][k]['test']}
        te_names = [n for n in names if tuple(int(p.split('_')[1]) for p in n.split('__')[:2]) in te
                    or (int(n.split('__')[0].split('_')[1]), int(n.split('__')[1].split('_')[1]), int(n.split('__')[2].split('_')[0])) in te]
        mf = Path(a.maps) / f'maps_{a.tag}_fold{k}.npz' if a.maps else None
        if mf is not None and mf.exists():
            z = np.load(mf)
            maps = {str(i): m for i, m in zip(z['sample_ids'], z['samples'][:, 0])}
            n_lab = same = same_v2 = 0
            for n in names:
                t, s, r = n.split('__')
                m = maps.get(f"T{t.split('_')[1]}_S{s.split('_')[1]}_{r}")
                if m is None:
                    continue
                dm = CD.droplet_mask_from_pred(m.astype(np.float32) / 255.0)
                dm = cv2.resize(dm.astype(np.uint8), (2560, 1920), interpolation=cv2.INTER_NEAREST) > 0
                dmg = cv2.resize(dm.astype(np.uint8), (CU.W, CU.H), interpolation=cv2.INTER_NEAREST) > 0
                eds = CU.eds_grid(n.replace('__', '/'), True)
                dmean = np.array([e[dmg].mean() for e in eds])
                x = cache[n]
                use = x['label'] >= 0
                enr = np.log((x['comp'][use] + 1e-3) / (dmean + 1e-3))
                lab = ((enr[:, None, :] - cent[None]) ** 2).sum(-1).argmin(1)
                lab2 = ((enr[:, None, :] - v2[None]) ** 2).sum(-1).argmin(1)
                n_lab += int(use.sum()); same += int((lab == x['label'][use]).sum()); same_v2 += int((lab2 == x['label'][use]).sum())
            print(f'    labels recomputed with the fold centroids: {same} of {n_lab} equal ({same / n_lab:.4%}); '
                  f'with the global v2 centroids only {same_v2 / n_lab:.2%} would be equal')
            assert same / n_lab > 0.9999
        if a.tag == 'recipe' and a.res == 448 and OLD.is_dir():
            iou, equal, found, total, low = [], 0, 0, 0, []
            for n in te_names:
                x = cache[n]
                with np.load(OLD / f'{n}.npz') as z:
                    y = {key: z[key] for key in z.files}
                bx, by = x['lab448'] > 0, y['lab448'] > 0
                v = float((bx & by).sum() / max((bx | by).sum(), 1)); iou.append(v)
                equal += np.array_equal(x['lab448'], y['lab448']) and np.array_equal(x['ids'], y['ids']) and np.array_equal(x['comp'], y['comp']) \
                    and np.array_equal(x['patches'], y['patches'])
                keys = {p.tobytes() for p in x['patches']}
                found += sum(p.tobytes() in keys for p in y['patches']); total += len(y['ids'])
                if v < 0.99:
                    low.append((n, round(v, 3), len(y['ids']), len(x['ids'])))
            print(f'    test droplets against the old cache: {len(te_names)}; lab448, ids, comp, patches identical on {equal}; crystal-pixel IoU '
                  f'median {np.median(iou):.4f} mean {np.mean(iou):.4f}; old crystals found with an identical patch {found} of {total} '
                  f'({found / total:.3%}); IoU < 0.99 (droplet, IoU, old n, new n): {low}')


if __name__ == '__main__':
    main()
