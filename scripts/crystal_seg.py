#!/usr/bin/env python
"""Crystal instance segmentation on full-resolution SEM (1920x2560) with Cellpose.

usage (Cellpose 4 / cpsam env):  crystal_seg.py --model cpsam --n 6 --fig results/figs/crystal_seg_cpsam.png
       (Cellpose 3 env, coffee-env):  crystal_seg.py --model cyto3 --diameter 30 --n 6 ...
       full run: --all --out /root/autodl-tmp/coffee_cache/crystals_<model>
Masks are saved as compressed npz (uint16 label image, full SEM resolution) per droplet.
"""
import argparse, json, time
from pathlib import Path
import cv2, numpy as np

ROOT = Path(__file__).resolve().parents[1]


def load_sem(rep, clahe):
    g = cv2.imread(str(rep / 'sem.jpg'), 0)
    if clahe:
        g = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(16, 16)).apply(g)
    return g


def build(model, gpu=True):
    from cellpose import models
    if model == 'cpsam':
        return models.CellposeModel(gpu=gpu)               # Cellpose-SAM (v4) default weights
    return models.CellposeModel(gpu=gpu, model_type=model)   # v3: cyto3 / nuclei


def segment(m, img, model, diameter, flow, cellprob):
    kw = dict(batch_size=32, flow_threshold=flow, cellprob_threshold=cellprob)
    if model == 'cpsam':
        out = m.eval(img, **kw)
    else:
        out = m.eval(img, diameter=diameter, channels=[0, 0], **kw)
    return out[0].astype(np.uint16)


def figure(items, path):
    import matplotlib; matplotlib.use('Agg'); import matplotlib.pyplot as plt
    from skimage.segmentation import find_boundaries
    fig, axes = plt.subplots(len(items), 2, figsize=(10, 5 * len(items)))
    axes = np.atleast_2d(axes)
    for k, (rep, img, lab) in enumerate(items):
        # crop 500x500 on the busiest region (most instances)
        cnt = cv2.boxFilter((find_boundaries(lab) > 0).astype(np.float32), -1, (500, 500))
        y, x = np.unravel_index(np.argmax(cnt), cnt.shape)
        y0 = int(np.clip(y - 250, 0, img.shape[0] - 500)); x0 = int(np.clip(x - 250, 0, img.shape[1] - 500))
        ci, cl = img[y0:y0 + 500, x0:x0 + 500], lab[y0:y0 + 500, x0:x0 + 500]
        axes[k, 0].imshow(img, cmap='gray'); axes[k, 0].add_patch(plt.Rectangle((x0, y0), 500, 500, fill=False, ec='r'))
        axes[k, 0].set_title(f'{rep}  n={lab.max()}', fontsize=8)
        rgb = np.dstack([ci, ci, ci]).astype(np.float32) / 255
        b = find_boundaries(cl, mode='inner')
        rgb[b] = [1, 0.2, 0.2]
        axes[k, 1].imshow(rgb); axes[k, 1].set_title('crystal outlines (zoom)', fontsize=8)
        for ax in axes[k]: ax.set_xticks([]); ax.set_yticks([])
    plt.tight_layout(); plt.savefig(path, dpi=90)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--model', default='cpsam')
    ap.add_argument('--diameter', type=float, default=30)
    ap.add_argument('--flow', type=float, default=0.4)
    ap.add_argument('--cellprob', type=float, default=0.0)
    ap.add_argument('--clahe', type=int, default=0)
    ap.add_argument('--n', type=int, default=6)
    ap.add_argument('--all', action='store_true')
    ap.add_argument('--out', default=None)
    ap.add_argument('--fig', default=None)
    ap.add_argument('--shard', default='0/1', help='i/k: process every k-th droplet starting at i')
    a = ap.parse_args()
    reps = sorted(ROOT.glob('data/Table_*/Sample_*/*_rep'))
    if not a.all:
        rng = np.random.RandomState(1)
        reps = [reps[i] for i in rng.choice(len(reps), a.n, replace=False)]
    i, k = (int(v) for v in a.shard.split('/'))
    reps = reps[i::k]
    m = build(a.model)
    out = Path(a.out) if a.out else None
    if out: out.mkdir(parents=True, exist_ok=True)
    items, stats = [], []
    for rep in reps:
        name = str(rep.relative_to(ROOT / 'data')).replace('/', '__')
        if out and (out / f'{name}.npz').exists():
            continue
        t0 = time.time()
        img = load_sem(rep, a.clahe)
        lab = segment(m, img, a.model, a.diameter, a.flow, a.cellprob)
        areas = np.bincount(lab.ravel())[1:]
        st = dict(rep=name, n=int(lab.max()), area_median=float(np.median(areas)) if len(areas) else 0.0, sec=round(time.time() - t0, 1))
        stats.append(st); print(st, flush=True)
        if out: np.savez_compressed(out / f'{name}.npz', masks=lab)
        if a.fig and len(items) < 4: items.append((name, img, lab))
    if a.fig: figure(items, ROOT / a.fig)
    if out: (out / f'stats_{i}of{k}.json').write_text(json.dumps(stats))


if __name__ == '__main__':
    main()
