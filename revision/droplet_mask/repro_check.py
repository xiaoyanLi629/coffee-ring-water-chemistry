"""Check that recomputing the salt map with the ORIGINAL droplet mask reproduces the cached targets."""
import os
import sys, numpy as np, cv2, random
from pathlib import Path
sys.path.insert(0, "src"); sys.path.insert(0, "scripts")
import crystal_unit_test as CU
import e2e_targets as ET
OLD = Path(os.environ.get('COFFEE_CACHE') or Path(os.environ.get('COFFEE_ROOT') or Path(__file__).resolve().parents[2]) / 'cache') / 'e2e_targets'
names = sorted(p.stem for p in OLD.glob("*.npz")); random.seed(0)
bad = 0
for n in random.sample(names, 12):
    z = np.load(OLD / f"{n}.npz")
    eds = CU.eds_grid(n.replace("__", "/"), True); m = CU.droplet_mask(eds)
    s = cv2.resize(np.clip((ET.zmax(eds, m) - 2) / 4, 0, 1).astype(np.float32), (448, 448), interpolation=cv2.INTER_AREA)
    s = (s * 255).round().astype(np.uint8)
    d = np.abs(s.astype(int) - z["salt"].astype(int))
    dm = (cv2.resize(m.astype(np.uint8), (448, 448), interpolation=cv2.INTER_NEAREST) != z["drop"]).sum()
    bad += d.max() > 1 or dm > 0
    print(n, "max salt diff", int(d.max()), "pixels differing", int((d > 1).sum()), "mask diff", int(dm))
print("droplets not reproduced:", bad, "of 12")
