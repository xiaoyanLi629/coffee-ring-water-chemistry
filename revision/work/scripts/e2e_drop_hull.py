#!/usr/bin/env python
"""Step 1 label v2: convex hull of the EDS droplet mask (the Otsu mask fragments on salt-poor droplets).
Adds 'drop_hull' to $COFFEE_CACHE/e2e_targets/<droplet>.npz and prints IoU(old, hull)."""
import os
import numpy as np
from pathlib import Path
from concurrent.futures import ProcessPoolExecutor
from skimage.morphology import convex_hull_image
T = Path(os.environ.get('COFFEE_CACHE') or Path(os.environ.get('COFFEE_ROOT') or Path(__file__).resolve().parents[3]) / 'cache') / 'e2e_targets'
def run(f):
    z = dict(np.load(f))
    d = z['drop'] > 0
    h = convex_hull_image(d) if d.any() else d
    z['drop_hull'] = h.astype(np.uint8)
    np.savez_compressed(f, **z)
    return (d & h).sum() / max(1, (d | h).sum())
if __name__ == '__main__':
    with ProcessPoolExecutor(32) as ex: r = np.array(list(ex.map(run, sorted(T.glob('*.npz')))))
    print('IoU(old, hull) median %.3f  p10 %.3f  n<0.8: %d / %d' % (np.median(r), np.percentile(r, 10), (r < 0.8).sum(), len(r)))
