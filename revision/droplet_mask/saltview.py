import os
import sys, json, re, numpy as np, cv2
from pathlib import Path
sys.path.insert(0, "src")
OLD = Path(os.environ.get('COFFEE_CACHE') or Path(os.environ.get('COFFEE_ROOT') or Path(__file__).resolve().parents[2]) / 'cache') / 'e2e_targets'; NEW = Path("revision/droplet_mask/e2e_targets_v2")
rep = json.loads((NEW / "report.json").read_text())
sids = ["T1_S1_4", "T4_S25_5", "T2_S5_1", "T3_S10_3"]
rows = []
for s in sids:
    t, a, r = re.match(r"T(\d)_S(\d+)_(\d)", s).groups(); n = f"Table_{t}__Sample_{a}__{r}_rep"
    g = cv2.imread(f"data/Table_{t}/Sample_{a}/{r}_rep/sem.jpg", 0)
    g = cv2.resize(g, (640, 480), interpolation=cv2.INTER_AREA)
    lo, hi = np.percentile(g, (1, 99)); g = np.clip((g.astype(np.float32) - lo) * 255 / max(hi - lo, 1), 0, 255).astype(np.uint8)
    tiles = []
    for tag, f in (("old", OLD), ("new", NEW)):
        z = np.load(f / f"{n}.npz")
        v = cv2.cvtColor(g, cv2.COLOR_GRAY2BGR)
        salt = cv2.resize(((z["salt"] > 127) & (z["drop"] > 0)).astype(np.uint8), (640, 480), interpolation=cv2.INTER_NEAREST)
        v[salt > 0] = (40, 40, 255)
        d = cv2.resize(z["drop"], (640, 480), interpolation=cv2.INTER_NEAREST)
        cs, _ = cv2.findContours(d.astype(np.uint8), cv2.RETR_LIST, cv2.CHAIN_APPROX_SIMPLE); cv2.drawContours(v, cs, -1, (0, 255, 255), 1)
        k = rep[n]["crystals_old" if tag == "old" else "crystals_new"]
        cv2.rectangle(v, (0, 0), (330, 22), (0, 0, 0), -1)
        cv2.putText(v, f"{s} {tag}: {k} reference crystals", (4, 16), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 255), 1)
        tiles.append(np.pad(v, ((2, 2), (2, 2), (0, 0)), constant_values=220))
    rows.append(np.hstack(tiles))
cv2.imwrite("revision/droplet_mask/review/salt_old_new.png", np.vstack(rows))
import e2e.data as D
d = list(D.E2EDataset.__init__.__defaults__); d[1] = NEW.resolve(); D.E2EDataset.__init__.__defaults__ = tuple(d)
