#!/usr/bin/env python
"""Training targets for the end-to-end model that are not in CoffeeRingDataset (448x448, SEM frame).

  drop : droplet mask from the registered EDS total signal (Step 1 label)
  salt : soft salt-crystal map from registered EDS: max over Ca/Cl/Mg/Na/S of the local z-score
         (Gaussian sigma 2, background sigma 12 within the droplet, robust noise inside the droplet),
         mapped to [0,1] by clip((z - 2) / 4)   (coverage target for crystal growth)
  phase: per-pixel phase label of the seed crystal (-1 = none / unlabelled), from crystal_ds3 labels
Saved: $COFFEE_CACHE/e2e_targets/<droplet>.npz (uint8 / int8)
"""
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
import cv2, numpy as np
from scipy import ndimage as ndi

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'src')); sys.path.insert(0, str(ROOT / 'scripts'))
from data.constants import ELEMENTS  # noqa
import crystal_unit_test as CU  # noqa
OUT = CU.C / 'e2e_targets'
DS = CU.C / 'crystal_ds3'
SALT = [ELEMENTS.index(e) for e in ('Ca', 'Cl', 'Mg', 'Na', 'S')]
S = 448


def zmax(eds, mask):
    inner = ndi.binary_erosion(mask, iterations=3); m = inner.astype(np.float32)
    zs = []
    for i in SALT:
        g = cv2.GaussianBlur(eds[i], (0, 0), 2.0)
        bg = cv2.GaussianBlur(g * m, (0, 0), 12) / (cv2.GaussianBlur(m, (0, 0), 12) + 1e-6)
        r = g - bg; v = r[inner]; mad = np.median(np.abs(v - np.median(v))) * 1.4826 + 1e-4
        zs.append(np.where(inner, r / mad, 0))
    return np.max(zs, 0)


def salt_map(Z, thr=4.0):
    """Soft salt target in [0, 1] with salt > 0.5 <=> z > thr: linear ramp from thr - 2 to thr + 2 (default clip((z - 2) / 4))."""
    return np.clip((Z - (thr - 2)) / 4, 0, 1)


def run(name):
    f = OUT / f'{name}.npz'
    if f.exists():
        return 1
    rep = name.replace('__', '/')
    try:
        eds = CU.eds_grid(rep, True)
        z = np.load(DS / f'{name}.npz')
    except FileNotFoundError:
        return 0
    mask = CU.droplet_mask(eds)
    Z = zmax(eds, mask)
    drop = cv2.resize(mask.astype(np.uint8), (S, S), interpolation=cv2.INTER_NEAREST)
    salt = cv2.resize(salt_map(Z).astype(np.float32), (S, S), interpolation=cv2.INTER_AREA)
    lab = z['lab448']; ids, lbl = z['ids'], z['label']
    lut = -np.ones(max(int(lab.max()), int(ids.max()) if len(ids) else 0) + 1, np.int8)
    lut[ids] = lbl
    ph = lut[lab]; ph[lab == 0] = -1
    np.savez_compressed(f, drop=drop.astype(np.uint8), salt=(salt * 255).round().astype(np.uint8), phase=ph.astype(np.int8))
    return 1


if __name__ == '__main__':
    OUT.mkdir(exist_ok=True)
    names = sorted(p.stem for p in DS.glob('*.npz'))
    with ProcessPoolExecutor(20) as ex:
        print('done', sum(ex.map(run, names)), 'of', len(names))
