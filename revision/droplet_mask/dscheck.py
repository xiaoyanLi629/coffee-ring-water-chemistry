import sys, re, numpy as np, runpy
from pathlib import Path
sys.path.insert(0, "src")
import e2e.data as D
NEW = Path("revision/droplet_mask/e2e_targets_v2").resolve()
d = list(D.E2EDataset.__init__.__defaults__); d[1] = NEW; D.E2EDataset.__init__.__defaults__ = tuple(d)
ds = D.E2EDataset("data", [(1, 1)], False, "data/derived/eds_registration.json", drop_key="drop_hull")
it = ds[3]
z = np.load(NEW / "Table_1__Sample_1__4_rep.npz")
print("dataset reads new targets:", ds.tdir == NEW, "| sample", it["sample_id"], "| drop equal:", bool((it["drop"].numpy() == z["drop_hull"]).all()), "| ref crystals", int(it["ref"].max() > 0), len(np.unique(it["ref"].numpy())) - 1)
