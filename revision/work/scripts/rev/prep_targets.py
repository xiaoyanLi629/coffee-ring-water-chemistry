#!/usr/bin/env python
"""Salt hot-spot threshold variants of the corrected training targets: cache/targets_z3 and cache/targets_z5.

Identical to revision/droplet_mask/e2e_targets_v2 ('drop', 'drop_hull', 'phase' copied) except 'salt', recomputed with
scripts/e2e_targets.salt_map(z, T), so that salt > 0.5 <=> z > T (the linear ramp moves from [2, 6] to [T-2, T+2]).
T = 4 is computed as well and must reproduce e2e_targets_v2 exactly on every droplet, otherwise nothing is accepted.
Phase labels: the paper configuration trains with --phase_label ref, where the phase of each seed is computed during
training from the EDS composition of its matched hot-spot instance (components of salt > 0.5, so they follow T) and
the --proto centroids of the fold; the stored 'phase' array is not read by that loss. It is copied unchanged. It still
holds the old labels (old seed crystals, centroids fitted on all droplets), so --phase_label given must not be used.
usage (project root):  python scripts/rev/prep_targets.py [--workers 16]
"""
import argparse
import json
import os
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import cv2
import numpy as np
from scipy import ndimage as ndi

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / 'src')); sys.path.insert(0, str(ROOT / 'scripts'))
import crystal_unit_test as CU  # noqa: E402
import e2e_targets as ET  # noqa: E402

V2 = ROOT.parent / 'droplet_mask/e2e_targets_v2'
THR = (3, 5)


def instances(salt, drop):
    """Reference hot spots as in src/e2e/data.py: components of salt > 0.5 inside the droplet with >= 3 px."""
    lab, _ = ndi.label((salt > 127) & (drop > 0))
    return int((np.bincount(lab.ravel())[1:] >= 3).sum())


def one(name):
    v2 = dict(np.load(V2 / f'{name}.npz'))
    eds = CU.eds_grid(name.replace('__', '/'), True)
    mask = cv2.resize(v2['drop'], (CU.W, CU.H), interpolation=cv2.INTER_NEAREST) > 0
    Z = ET.zmax(eds, mask)
    salt = {}
    for T in (3, 4, 5):
        assert np.array_equal(ET.salt_map(Z, T) > 0.5, Z > T), (name, T)           # the equivalence on the EDS grid
        s = cv2.resize(ET.salt_map(Z, T).astype(np.float32), (ET.S, ET.S), interpolation=cv2.INTER_AREA)
        salt[T] = (s * 255).round().astype(np.uint8)
    diff4 = int((salt[4] != v2['salt']).sum())
    assert (salt[3] >= salt[4]).all() and (salt[4] >= salt[5]).all(), name
    for T in THR:
        d = ROOT / f'cache/targets_z{T}'
        tmp = d / f'{name}.{os.getpid()}.tmp.npz'
        np.savez_compressed(tmp, drop=v2['drop'], drop_hull=v2['drop_hull'], salt=salt[T], phase=v2['phase'])
        os.replace(tmp, d / f'{name}.npz')
    stat = {f'z{T}': dict(salt_px=int(((salt[T] > 127) & (v2['drop'] > 0)).sum()), instances=instances(salt[T], v2['drop'])) for T in (3, 4, 5)}
    return name, diff4, stat


def _init():
    cv2.setNumThreads(1)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--workers', type=int, default=16)
    a = ap.parse_args()
    os.environ['OMP_NUM_THREADS'] = '1'
    names = sorted(p.stem for p in V2.glob('*.npz'))
    assert len(names) == 625, len(names)
    for T in THR:
        (ROOT / f'cache/targets_z{T}').mkdir(parents=True, exist_ok=True)
    with ProcessPoolExecutor(a.workers, initializer=_init) as ex:
        res = list(ex.map(one, names))
    bad = [n for n, d, _ in res if d]
    print(f'T=4 against e2e_targets_v2: {len(res) - len(bad)} of {len(res)} droplets identical, {len(bad)} differ')
    assert not bad, bad[:5]
    summ = {}
    for T in (3, 4, 5):
        px = np.array([s[f'z{T}']['salt_px'] for _, _, s in res]); n = np.array([s[f'z{T}']['instances'] for _, _, s in res])
        summ[f'z{T}'] = dict(salt_px_total=int(px.sum()), salt_px_median=float(np.median(px)), instances_total=int(n.sum()),
                             instances_median=float(np.median(n)), droplets_without_instance=int((n == 0).sum()))
        print(f'z{T}', summ[f'z{T}'])
    for T in THR:
        (ROOT / f'cache/targets_z{T}/report.json').write_text(json.dumps(
            dict(threshold=T, source=str(V2), t4_identical_to_source=True, summary=summ,
                 droplets={n: s[f'z{T}'] for n, _, s in res})))


if __name__ == '__main__':
    main()
