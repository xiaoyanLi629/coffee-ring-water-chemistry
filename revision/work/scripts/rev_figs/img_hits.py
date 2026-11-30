#!/usr/bin/env python
"""Size of the EDS hot spots that the seeds hit or miss, all 625 test droplets, main_recipe_s0-4 (b8 identity outputs).

Definitions of the step table (seed_scores of src/e2e/train.py and eval_crystal_strata.py): reference instance =
4-connected component of salt > 0.5 inside the training droplet mask, >= 3 px in 448-px units; hit = touched by the seed
pixels inside that mask dilated by 2 px at 896 (1 px at 448). Pooled over instances and seeds. The pooled recall must
reproduce crystal_strata.json; the median sizes are not part of that file, hence this script.
Writes img_data/hits.json.
"""
import json
from concurrent.futures import ProcessPoolExecutor

import numpy as np
from scipy import ndimage as ndi

import img_common as C


def one(job):
    run, f = job
    z = np.load(C.B8 / run / f'fold{f}' / 'identity.npz')
    ids = [str(s) for s in z['sample_ids']]; seeds = z['seeds']
    size, hit = [], []
    for i, sid in enumerate(ids):
        d448, s448 = C.targets(sid)
        d = C.to_size(d448, 896) > 0
        s = np.repeat(np.repeat(s448, 2, 0), 2, 1)
        ref, n = ndi.label((s > 0.5) & d)
        sz = np.bincount(ref.ravel(), minlength=n + 1)
        keep = np.flatnonzero((sz >= 12) & (np.arange(n + 1) > 0))
        if not len(keep):
            continue
        sm = (seeds[i] > 0) & d
        det = np.zeros(n + 1, bool)
        if sm.any():
            det[np.unique(ref[ndi.binary_dilation(sm, iterations=2)])] = True
        size.append(sz[keep] // 4); hit.append(det[keep])
        assert (sz[keep] % 4 == 0).all()
    return np.concatenate(size), np.concatenate(hit)


def main():
    jobs = [(r, f) for r in C.SINGLE for f in range(5)]
    with ProcessPoolExecutor(8) as ex:
        res = list(ex.map(one, jobs))
    size = np.concatenate([a for a, _ in res]); hit = np.concatenate([b for _, b in res])
    bins = [(3, 5), (5, 10), (10, 20), (20, 50), (50, 10 ** 9)]
    out = dict(n_seeds=len(C.SINGLE), n_instances=int(len(size) // len(C.SINGLE)),
               recall_all=float(hit.mean()), recall_ge10=float(hit[size >= 10].mean()),
               recall_bins=[float(hit[(size >= a) & (size < b)].mean()) for a, b in bins],
               n_bins=[int(((size >= a) & (size < b)).sum() // len(C.SINGLE)) for a, b in bins],
               median_size_hit=float(np.median(size[hit])), median_size_missed=float(np.median(size[~hit])),
               share_missed_le5=float((size[~hit] <= 5).mean()), share_missed_lt5=float((size[~hit] < 5).mean()),
               share_missed_lt10=float((size[~hit] < 10).mean()))
    (C.DATA / 'hits.json').write_text(json.dumps(out, indent=1))
    print(json.dumps(out, indent=1))


if __name__ == '__main__':
    main()
