import os
import json, numpy as np
from pathlib import Path
q = json.load(open("revision/droplet_mask/qc_v2.json")); O = Path(os.environ.get('COFFEE_CACHE') or Path(os.environ.get('COFFEE_ROOT') or Path(__file__).resolve().parents[2]) / 'cache') / 'e2e_targets'
import re
rows = []
for s, v in q.items():
    t, a, r = re.match(r"T(\d)_S(\d+)_(\d)_rep", s).groups(); n = f"Table_{t}__Sample_{a}__{r}_rep"
    new = np.load(f"revision/droplet_mask/masks_v2/{n}.npz")["drop_hull"] > 0; old = np.load(O / f"{n}.npz")["drop_hull"] > 0
    rows.append((v["iou_old"], new.sum() / max(old.sum(), 1), new.mean(), old.mean(), v["source"]))
iou = np.array([r[0] for r in rows]); ar = np.array([r[1] for r in rows]); ok = iou >= 0.9
print("changed (IoU<0.9):", int((~ok).sum()), " of which IoU<0.5:", int((iou < 0.5).sum()))
print("other droplets: IoU new-old median %.3f p5 %.3f ; area new/old median %.3f" % (np.median(iou[ok]), np.percentile(iou[ok], 5), np.median(ar[ok])))
print("mean droplet area fraction old %.3f new %.3f" % (np.mean([r[3] for r in rows]), np.mean([r[2] for r in rows])))
from collections import Counter; print(Counter(r[4] for r in rows))
