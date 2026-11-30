"""Circularity / aspect ratio of every droplet mask -> results/analysis/droplet_shape.json; 'round' = circularity >= 0.85 and aspect >= 0.92."""
import os
import json, glob, numpy as np, cv2
from pathlib import Path
out = {}
for f in sorted(glob.glob(str(Path(os.environ.get('COFFEE_CACHE') or Path(os.environ.get('COFFEE_ROOT') or Path(__file__).resolve().parents[3]) / 'cache') / 'e2e_targets/*.npz'))):
    name = Path(f).stem; t, s, rep = name.split('__'); sid = f"T{t.split('_')[1]}_S{s.split('_')[1]}_{rep}"
    m = (np.load(f)['drop_hull'] > 0).astype(np.uint8)
    cnt, _ = cv2.findContours(m, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
    if not cnt: continue
    c = max(cnt, key=cv2.contourArea); A, P = cv2.contourArea(c), cv2.arcLength(c, True)
    (w, h) = cv2.minAreaRect(c)[1]; circ = 4 * np.pi * A / max(P, 1) ** 2; ar = min(w, h) / max(max(w, h), 1)
    out[sid] = dict(circ=round(float(circ), 3), aspect=round(float(ar), 3), area_frac=round(float(m.mean()), 3), round=bool(circ >= 0.85 and ar >= 0.92))
json.dump(out, open('results/analysis/droplet_shape.json', 'w'))
print(len(out), 'droplets,', sum(v['round'] for v in out.values()), 'round')
