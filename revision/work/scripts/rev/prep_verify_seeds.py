#!/usr/bin/env python
"""Check scripts/rev/prep_crystal_seeds.py on recipe fold 0 against the old crystal_ds3 cache (test droplets of the fold,
where both come from the same checkpoint). Build first, with the OLD centroids so labels are comparable:
  python scripts/rev/prep_crystal_seeds.py --tag recipe --res 448 --fold 0 --droplets test --device cpu \
      --phases results/crystal_phases_v2.json --out /tmp/rev_seed_check --save_maps /tmp/rev_seed_check_maps.npz
usage (project root):  python scripts/rev/prep_verify_seeds.py --new /tmp/rev_seed_check --maps /tmp/rev_seed_check_maps.npz
With --from_old_maps DIR the crystal processing is first run on the OLD cached maps into DIR and DIR is compared
(any difference would then come from the code, not from the predictions):
  python scripts/rev/prep_verify_seeds.py --from_old_maps /tmp/rev_seed_oldmaps
"""
import os
import argparse
import json
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
C = Path(os.environ.get('COFFEE_CACHE') or Path(os.environ.get('COFFEE_ROOT') or Path(__file__).resolve().parents[4]) / 'cache')


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--new', default=None); ap.add_argument('--maps', default=None); ap.add_argument('--from_old_maps', default=None)
    ap.add_argument('--workers', type=int, default=8)
    ap.add_argument('--old', default=str(C / 'crystal_ds3')); ap.add_argument('--fold', type=int, default=0)
    a = ap.parse_args()
    te = {tuple(x) for x in json.loads((ROOT / 'data/splits/cv5_seed2026.json').read_text())['folds'][a.fold]['test']}
    names = sorted(f'Table_{t}__Sample_{s}__{d.name}' for t, s in te for d in (ROOT / f'data/Table_{t}/Sample_{s}').glob('*_rep'))
    if a.from_old_maps:
        sys.path.insert(0, str(ROOT / 'scripts'))
        import crystal_dataset as CD
        o = np.load(C / f'unet_pc448_reg/fold{a.fold}/maps_test.npz')
        om = {str(i): m.astype(np.float32) / 255.0 for i, m in zip(o['sample_ids'], o['samples'][:, 0])}
        a.new = a.from_old_maps; Path(a.new).mkdir(parents=True, exist_ok=True)
        jobs = []
        for n in names:
            t, s, k = n.split('__')
            jobs.append((n.replace('__', '/'), om[f"T{t.split('_')[1]}_S{s.split('_')[1]}_{k}"], dict(out=a.new)))
        with ProcessPoolExecutor(a.workers) as ex:
            print('processed', len(list(ex.map(CD.process, jobs))), 'droplets from the old cached maps')
    assert a.new, '--new or --from_old_maps'
    if a.maps:
        z = np.load(a.maps); o = np.load(C / f'unet_pc448_reg/fold{a.fold}/maps_test.npz')
        om = dict(zip(o['sample_ids'].astype(str), o['samples'][:, 0]))
        d = np.stack([np.abs(m[0].astype(int) - om[i].astype(int)) for i, m in zip(z['sample_ids'].astype(str), z['samples'])])
        print(f'predicted maps vs old maps_test (uint8): {len(d)} droplets, max |diff| {d.max()}, fraction of pixels differing {(d > 0).mean():.2e}')
    same_lab = same_all = same_label = 0; iou, dn, agree, matched, total_old, total_new = [], [], 0, 0, 0, 0
    for n in names:
        x, y = dict(np.load(Path(a.new) / f'{n}.npz')), dict(np.load(Path(a.old) / f'{n}.npz'))
        assert set(x) == set(y) and all(x[k].dtype == y[k].dtype and x[k].shape[1:] == y[k].shape[1:] for k in y), n
        lx, ly = x['lab448'], y['lab448']
        bx, by = lx > 0, ly > 0
        iou.append((bx & by).sum() / max((bx | by).sum(), 1)); dn.append(len(x['ids']) - len(y['ids']))
        total_old += len(y['ids']); total_new += len(x['ids'])
        if np.array_equal(lx, ly) and np.array_equal(x['ids'], y['ids']):
            same_lab += 1
        if all(np.array_equal(x[k], y[k]) for k in y):
            same_all += 1
        # crystals matched by identical patch and features (independent of the id numbering)
        key = {x['patches'][i].tobytes(): i for i in range(len(x['ids']))}
        for j in range(len(y['ids'])):
            i = key.get(y['patches'][j].tobytes())
            if i is not None:
                matched += 1; agree += int(x['label'][i] == y['label'][j])
    iou = np.array(iou); dn = np.array(dn)
    for n, v in zip(names, iou):
        if v < 0.99:
            print(f'  low overlap: {n} IoU {v:.4f}')
    print(f'{len(names)} test droplets of fold {a.fold}: identical in every array {same_all}, identical lab448 + ids {same_lab}')
    print(f'crystal-pixel IoU: median {np.median(iou):.4f} mean {iou.mean():.4f} min {iou.min():.4f}; droplets with IoU < 0.99: {(iou < 0.99).sum()}')
    print(f'crystals: old {total_old} new {total_new}; per-droplet count difference max |{np.abs(dn).max()}|; droplets with equal count {(dn == 0).sum()}')
    print(f'old crystals found again with an identical 96-px patch: {matched} of {total_old} ({matched / total_old:.4%}); same label {agree} ({agree / max(matched, 1):.4%})')


if __name__ == '__main__':
    main()
