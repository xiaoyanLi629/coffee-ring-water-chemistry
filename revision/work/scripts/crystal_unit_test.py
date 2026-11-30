#!/usr/bin/env python
"""Are SEM crystals real compositional units of the EDS signal?

Per droplet:
  1. Crystal instances on full-res SEM = merge of
       cyto3 instances that stand out from their surroundings (removes tessellation of textured deposits),
       dark blobs from a black-hat filter (dark rim crystals),
       Cellpose-SAM small particles that stand out,
     restricted to the droplet (from the registered EDS total signal).
  2. Everything is evaluated on the 758x1010 EDS grid in the SEM frame (labels nearest-downsampled).
  3. For each element: partition R2 = between-crystal variance / total variance over crystal pixels,
     and enrichment = mean EDS inside crystals / mean EDS of the droplet.
     Control: the same crystal masks shifted by 15-30 EDS px (sizes and count kept).
     Done with registered EDS and with the raw (unregistered) EDS.
Writes results/crystal_unit_test.json and results/figs/crystal_merge.png (first 4 droplets).
usage: crystal_unit_test.py [--n 60] [--fig]
"""
import os
import argparse, json, sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
import cv2, numpy as np
from scipy import ndimage as ndi

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'src'))
from data.constants import ELEMENTS  # noqa
C = Path(os.environ.get('COFFEE_CACHE') or Path(os.environ.get('COFFEE_ROOT') or Path(__file__).resolve().parents[3]) / 'cache')
H, W = 758, 1010
REG = {r['rep']: r['use'] for r in json.loads((ROOT / 'data/derived/eds_registration.json').read_text())['droplets']}


def eds_grid(rep, align):
    out = []
    for e in ELEMENTS:
        g = cv2.resize(cv2.imread(str(ROOT / 'data' / rep / f'{e}.jpeg'), 0), (W, H), interpolation=cv2.INTER_AREA).astype(np.float32)
        g[g < 5] = 0
        if align:
            a = REG[rep]
            g = cv2.warpAffine(g, np.float32([[a['s'], 0, a['tx']], [0, a['s'], a['ty']]]), (W, H), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)
        out.append(g / 255.0)
    return np.stack(out)


def droplet_mask(eds):
    tot = cv2.GaussianBlur(sum(e / (e.mean() + 1e-6) for e in eds), (0, 0), 8)
    b8 = cv2.normalize(tot, None, 0, 255, cv2.NORM_MINMAX).astype(np.uint8)
    _, bw = cv2.threshold(b8, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    n, lab, st, _ = cv2.connectedComponentsWithStats(bw, 8)
    m = lab == 1 + np.argmax(st[1:, cv2.CC_STAT_AREA])
    return ndi.binary_fill_holes(m)


def contrast_filter(lab, img, thr):
    """Keep instances whose mean differs from a 4-px ring around them by > thr * ring std."""
    if lab.max() == 0:
        return lab
    dil = ndi.grey_dilation(lab, size=(9, 9))
    ring = np.where(lab == 0, dil, 0)
    ids = np.arange(1, lab.max() + 1)
    mi = ndi.mean(img, lab, ids); mr = ndi.mean(img, ring, ids); sr = ndi.standard_deviation(img, ring, ids)
    keep = np.abs(mi - mr) > thr * (np.nan_to_num(sr) + 5)
    lut = np.zeros(lab.max() + 1, np.int32); lut[ids[keep]] = np.arange(1, keep.sum() + 1)
    return lut[lab]


def add_instances(base, new, max_overlap=0.3):
    out = base.copy(); nxt = out.max() + 1
    ids = np.unique(new); ids = ids[ids > 0]
    if len(ids) == 0:
        return out
    sizes = ndi.sum(np.ones_like(new), new, ids)
    over = ndi.sum(base > 0, new, ids)
    for i, sz, ov in zip(ids, sizes, over):
        if ov / max(sz, 1) <= max_overlap:
            m = (new == i) & (out == 0)
            out[m] = nxt; nxt += 1
    return out


def crystals(rep):
    name = rep.replace('/', '__')
    sem = cv2.imread(str(ROOT / 'data' / rep / 'sem.jpg'), 0).astype(np.float32)
    cy = np.load(C / 'crystals_cyto3' / f'{name}.npz')['masks'].astype(np.int32)
    cp = np.load(C / 'crystals_cpsam' / f'{name}.npz')['masks'].astype(np.int32)
    cy = contrast_filter(cy, sem, 1.0)
    cp = contrast_filter(cp, sem, 1.0)
    se = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (41, 41))
    bh = cv2.morphologyEx(cv2.GaussianBlur(sem, (0, 0), 1.5), cv2.MORPH_BLACKHAT, se)
    thr = bh.mean() + 4 * bh.std()
    dk, _ = ndi.label(bh > thr)
    sz = np.bincount(dk.ravel()); dk[np.isin(dk, np.where(sz < 80)[0])] = 0
    # restrict every source to the droplet (registered EDS total signal, upsampled to SEM resolution)
    dm = cv2.resize(droplet_mask(eds_grid(rep, True)).astype(np.uint8), (sem.shape[1], sem.shape[0]), interpolation=cv2.INTER_NEAREST) > 0
    cy, dk, cp = (np.where(dm, x, 0) for x in (cy, dk, cp))
    lab = add_instances(np.zeros_like(cy), cy)
    lab = add_instances(lab, dk)
    lab = add_instances(lab, cp)
    return sem, cy, dk, cp, lab


def partition_stats(lab, eds, mask):
    """lab on EDS grid; returns per-element (R2_between, enrichment, n)."""
    lab = np.where(mask, lab, 0)
    ids = np.unique(lab); ids = ids[ids > 0]
    if len(ids) < 5:
        return None
    inside = lab > 0
    r2, enr = [], []
    for e in eds:
        v = e[inside]
        tot = ((v - v.mean()) ** 2).sum() + 1e-9
        mu = ndi.mean(e, lab, ids); n = ndi.sum(np.ones_like(e), lab, ids)
        between = (n * (mu - v.mean()) ** 2).sum()
        r2.append(between / tot)
        enr.append(v.mean() / (e[mask].mean() + 1e-9))
    return np.array(r2), np.array(enr), len(ids)


def shifted(lab, rng):
    a = rng.uniform(0, 2 * np.pi); d = rng.uniform(15, 30)
    return ndi.shift(lab, (d * np.sin(a), d * np.cos(a)), order=0, mode='constant', cval=0)


def analyse(rep):
    try:
        sem, cy, dk, cp, lab = crystals(rep)
    except FileNotFoundError:
        return None
    labg = cv2.resize(lab.astype(np.float32), (W, H), interpolation=cv2.INTER_NEAREST).astype(np.int32)
    rng = np.random.RandomState(abs(hash(rep)) % 2**31)
    res = dict(rep=rep, n_cyto3=int(len(np.unique(cy)) - 1), n_dark=int(len(np.unique(dk)) - 1), n_cpsam=int(len(np.unique(cp)) - 1), n_merged=int(lab.max()), area_frac=float((labg > 0).mean()))
    for tag, align in (('aligned', True), ('raw', False)):
        eds = eds_grid(rep, align)
        mask = droplet_mask(eds_grid(rep, True))
        t = partition_stats(labg, eds, mask)
        if t is None:
            return None
        sh = [partition_stats(shifted(labg, rng), eds, mask) for _ in range(4)]
        sh = [x for x in sh if x is not None]
        res[tag] = dict(r2=t[0].tolist(), enrich=t[1].tolist(),
                        r2_shift=np.mean([x[0] for x in sh], 0).tolist(), enrich_shift=np.mean([x[1] for x in sh], 0).tolist(), n=t[2])
    return res


def figure(reps, path):
    import matplotlib; matplotlib.use('Agg'); import matplotlib.pyplot as plt
    from skimage.segmentation import find_boundaries
    fig, axes = plt.subplots(len(reps), 3, figsize=(13, 4.4 * len(reps)))
    for k, rep in enumerate(reps):
        sem, cy, dk, cp, lab = crystals(rep)
        eds = eds_grid(rep, True)
        tot = cv2.resize(sum(e / (e.mean() + 1e-6) for e in eds[[1, 2, 4, 6]]), (sem.shape[1], sem.shape[0]))
        y, x = np.unravel_index(np.argmax(cv2.boxFilter((lab > 0).astype(np.float32), -1, (450, 450))), lab.shape)
        y0 = int(np.clip(y - 225, 0, sem.shape[0] - 450)); x0 = int(np.clip(x - 225, 0, sem.shape[1] - 450))
        sl = (slice(y0, y0 + 450), slice(x0, x0 + 450))
        g = sem[sl] / 255.0
        rgb = np.dstack([g, g, g])
        for src, col in ((cy, (0.2, 1, 0.2)), (dk, (0.3, 0.6, 1)), (cp, (1, 0.3, 0.3))):
            pass
        b = find_boundaries(lab[sl], mode='inner'); rgb[b] = (1, 0.85, 0)
        axes[k, 0].imshow(sem, cmap='gray'); axes[k, 0].add_patch(plt.Rectangle((x0, y0), 450, 450, fill=False, ec='r')); axes[k, 0].set_title(f'{rep}  crystals={lab.max()}', fontsize=8)
        axes[k, 1].imshow(rgb); axes[k, 1].set_title('merged crystal outlines', fontsize=8)
        t = tot[sl]; t = (t / (np.percentile(t, 99.5) + 1e-6)).clip(0, 1)
        o = np.dstack([np.maximum(g * 0.55, t), g * 0.55, g * 0.55]); o[b] = (1, 0.85, 0)
        axes[k, 2].imshow(o); axes[k, 2].set_title('registered EDS (Ca+Cl+Na+S, red) + outlines', fontsize=8)
        for ax in axes[k]: ax.set_xticks([]); ax.set_yticks([])
    plt.tight_layout(); plt.savefig(path, dpi=85)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--n', type=int, default=0, help='0 = all segmented droplets')
    ap.add_argument('--fig', action='store_true')
    a = ap.parse_args()
    have = sorted(p.stem for p in (C / 'crystals_cyto3').glob('*.npz'))
    have = [h for h in have if (C / 'crystals_cpsam' / f'{h}.npz').exists()]
    reps = [h.replace('__', '/') for h in have]
    if a.n:
        rng = np.random.RandomState(0); reps = [reps[i] for i in rng.choice(len(reps), min(a.n, len(reps)), replace=False)]
    if a.fig:
        figure(reps[:4], ROOT / 'results/figs/crystal_merge.png')
    with ProcessPoolExecutor(24) as ex:
        res = [r for r in ex.map(analyse, reps) if r is not None]
    summ = {}
    for tag in ('aligned', 'raw'):
        for k in ('r2', 'r2_shift', 'enrich', 'enrich_shift'):
            arr = np.array([r[tag][k] for r in res])
            summ[f'{tag}_{k}'] = {e: round(float(np.median(arr[:, i])), 3) for i, e in enumerate(ELEMENTS)}
    summ['n_droplets'] = len(res)
    summ['crystals_per_droplet_median'] = float(np.median([r['n_merged'] for r in res]))
    (ROOT / 'results/crystal_unit_test.json').write_text(json.dumps(dict(summary=summ, droplets=res), indent=1))
    for k, v in summ.items(): print(k, v)


if __name__ == '__main__':
    main()
