#!/usr/bin/env python
"""3a reference: crystal instances defined from registered EDS (salt-element hot spots), and a figure to check them.

Per droplet, on the 758x1010 EDS grid in the SEM frame:
  for each salt element (Ca, Cl, Mg, Na, S): residual = G(sigma=1) EDS - local background (G sigma=12 within droplet),
  z = residual / robust noise (MAD inside droplet); Z = max over salt elements.
  Hot-spot instances = connected components of Z > Z_THR with area >= MIN_AREA px, split by seeded watershed on Z.
Saved: /root/autodl-tmp/coffee_cache/crystal_ref/<droplet>.npz  (ref int32 HxW, z float16 HxW, dom int8 per instance)
usage: crystal_ref.py [--fig N] [--all]
"""
import argparse, os, sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
import cv2, numpy as np
from scipy import ndimage as ndi

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'src')); sys.path.insert(0, str(ROOT / 'scripts'))
from data.constants import ELEMENTS  # noqa
import crystal_unit_test as CU  # noqa
OUT = CU.C / 'crystal_ref'; OUT.mkdir(exist_ok=True)
SALT = [ELEMENTS.index(e) for e in ('Ca', 'Cl', 'Mg', 'Na', 'S')]
Z_THR = float(os.environ.get('Z_THR', 3.0)); MIN_AREA = int(os.environ.get('MIN_AREA', 4))


def zmap(eds, mask):
    zs = []
    m = mask.astype(np.float32)
    for i in SALT:
        g = cv2.GaussianBlur(eds[i], (0, 0), 1.0)
        bg = cv2.GaussianBlur(g * m, (0, 0), 12) / (cv2.GaussianBlur(m, (0, 0), 12) + 1e-6)
        r = g - bg
        v = r[mask]; mad = np.median(np.abs(v - np.median(v))) * 1.4826 + 1e-4
        zs.append(np.where(mask, r / mad, 0))
    zs = np.stack(zs)
    return zs.max(0), zs.argmax(0)


def reference(rep):
    eds = CU.eds_grid(rep, True)
    mask = CU.droplet_mask(eds)
    Z, dom = zmap(eds, ndi.binary_erosion(mask, iterations=3))
    bw = Z > Z_THR
    pk = (Z == ndi.maximum_filter(Z, size=5)) & bw
    mk, _ = ndi.label(pk)
    from skimage.segmentation import watershed
    lab = watershed(-Z, mk, mask=bw)
    ids, cnt = np.unique(lab, return_counts=True)
    small = ids[(cnt < MIN_AREA) & (ids > 0)]
    lab[np.isin(lab, small)] = 0
    u = np.unique(lab); lut = np.zeros(lab.max() + 1, np.int32); lut[u[u > 0]] = np.arange(1, (u > 0).sum() + 1)
    lab = lut[lab]
    n = lab.max()
    d = ndi.labeled_comprehension(dom, lab, np.arange(1, n + 1), lambda x: np.bincount(x, minlength=5).argmax(), np.int8, 0) if n else np.zeros(0, np.int8)
    return eds, mask, Z, lab, d


def save(rep):
    name = rep.replace('/', '__'); f = OUT / f'{name}.npz'
    if f.exists():
        return rep
    try:
        eds, mask, Z, lab, d = reference(rep)
    except Exception as e:  # missing files
        return None
    np.savez_compressed(f, ref=lab.astype(np.int32), z=Z.astype(np.float16), dom=d, mask=mask)
    return rep


def figure(reps, path):
    import matplotlib; matplotlib.use('Agg'); import matplotlib.pyplot as plt
    from skimage.segmentation import find_boundaries
    fig, axes = plt.subplots(len(reps), 3, figsize=(15, 5 * len(reps)))
    for k, rep in enumerate(reps):
        eds, mask, Z, lab, d = reference(rep)
        sem = cv2.resize(cv2.imread(str(ROOT / 'data' / rep / 'sem.jpg'), 0), (CU.W, CU.H), interpolation=cv2.INTER_AREA) / 255.0
        y, x = np.unravel_index(np.argmax(cv2.boxFilter((lab > 0).astype(np.float32), -1, (180, 180))), lab.shape)
        y0 = int(np.clip(y - 90, 0, CU.H - 180)); x0 = int(np.clip(x - 90, 0, CU.W - 180)); sl = (slice(y0, y0 + 180), slice(x0, x0 + 180))
        b = find_boundaries(lab[sl], mode='inner')
        g = sem[sl]; rgb = np.dstack([g, g, g]); rgb[b] = (1, 0.85, 0)
        sal = eds[SALT].sum(0)[sl]; sal = (sal / (np.percentile(sal, 99.5) + 1e-6)).clip(0, 1)
        ov = np.dstack([sal, sal * 0.4, g * 0.3]); ov[b] = (0, 1, 1)
        axes[k, 0].imshow(sem, cmap='gray'); axes[k, 0].add_patch(plt.Rectangle((x0, y0), 180, 180, fill=False, ec='r'))
        axes[k, 0].set_title(f'{rep}  ref instances={lab.max()}', fontsize=9)
        axes[k, 1].imshow(rgb); axes[k, 1].set_title('SEM + EDS-reference outlines', fontsize=9)
        axes[k, 2].imshow(ov); axes[k, 2].set_title('EDS salt sum (Ca+Cl+Mg+Na+S) + outlines', fontsize=9)
        for ax in axes[k]: ax.set_xticks([]); ax.set_yticks([])
    plt.tight_layout(); plt.savefig(path, dpi=80)


def all_reps():
    return [h.stem.replace('__', '/') for h in sorted((CU.C / 'crystals_cyto3').glob('*.npz')) if (CU.C / 'crystals_cpsam' / h.name).exists()]


if __name__ == '__main__':
    ap = argparse.ArgumentParser(); ap.add_argument('--fig', type=int, default=0); ap.add_argument('--all', action='store_true'); a = ap.parse_args()
    reps = all_reps()
    if a.fig:
        rng = np.random.RandomState(1); figure([reps[i] for i in rng.choice(len(reps), a.fig, replace=False)], ROOT / 'results/figs/crystal_ref_check.png')
    if a.all:
        with ProcessPoolExecutor(16) as ex:
            done = [r for r in ex.map(save, reps) if r is not None]
        print('saved', len(done))
