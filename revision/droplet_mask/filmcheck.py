"""For each droplet: where there is a continuous dark film (SEI droplets), compare the mask outline with the film boundary
found as the outermost strong step from dark film to bright substrate along rays. Reports, per mask version, the share of rays
whose outline lies inside the film edge by more than 10 full-res px (cutting) or outside by more than 25 px (loose)."""
import json, re, sys, numpy as np, cv2
from pathlib import Path
from concurrent.futures import ProcessPoolExecutor
sys.path.insert(0, "revision/droplet_mask")
import refine_masks as RM
D = RM.D
def deposit_edge(img, centre, ang, R):
    off = RM.edge_offsets(img, centre, ang, R)
    return off
def one(sid):
    t, s, r = re.match(r"T(\d)_S(\d+)_(\d)_rep", sid).groups(); n = f"Table_{t}__Sample_{s}__{r}_rep"
    g = cv2.imread(f"data/Table_{t}/Sample_{s}/{r}_rep/sem.jpg", 0)
    img = cv2.medianBlur(cv2.resize(g, (1280, 960), interpolation=cv2.INTER_AREA), 7)
    out = {}
    for ver in ("masks", "masks_v2"):
        m = np.load(D / ver / f"{n}.npz")["drop_hull"].astype(np.uint8)
        c, ang, R = RM.contour_radii(m)
        off = RM.edge_offsets(img, c, ang, R) * RM.SCALE          # full px, positive = deposit edge lies inside the outline
        ok = ~np.isnan(off)
        out[ver] = dict(cut=float((ok & (off < -10)).mean()), loose=float((ok & (off > 25)).mean()), med=float(np.nanmedian(off)))
    return sid, out
if __name__ == "__main__":
    ids = list(json.load(open(D / "qc.json")))
    with ProcessPoolExecutor(20) as ex: res = dict(ex.map(one, ids))
    for ver in ("masks", "masks_v2"):
        v = [res[s][ver] for s in ids]
        print(ver, "median offset", np.median([x["med"] for x in v]).round(1), "| droplets with >10% rays cut:", sum(x["cut"] > 0.10 for x in v), "| >30% rays loose:", sum(x["loose"] > 0.30 for x in v))
    json.dump(res, open(D / "edge_check.json", "w"))
    idx = {d["sid"]: d["n"] for d in json.load(open(D / "review/index.json"))}
    worst = sorted(ids, key=lambda s: -res[s]["masks_v2"]["cut"])[:30]
    print("v2 most cut:", [(idx[s], s[:-4], round(res[s]["masks_v2"]["cut"], 2)) for s in worst])
    lo = sorted(ids, key=lambda s: -res[s]["masks_v2"]["loose"])[:20]
    print("v2 most loose:", [(idx[s], s[:-4], round(res[s]["masks_v2"]["loose"], 2)) for s in lo])
