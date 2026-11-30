#!/usr/bin/env python
"""Review sheets for the new droplet masks (run from the project root).

 revision/droplet_mask/review/sheet_NN.png : 42 droplets per sheet (6 x 7), red = new mask, thin yellow = old EDS hull
 revision/droplet_mask/review/thumbs/<sid>.jpg : 640x480 SEM thumbnail without outlines (for the review page)
 revision/droplet_mask/review/index.json : per droplet number, sheet, outlines (480-wide polygons) and QC values
Order: droplets whose mask changed most come first.
usage: render_masks.py [--masks revision/droplet_mask/masks]
"""
import os
import argparse
import json
import re
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import cv2
import numpy as np

ROOT = Path(".").resolve()
OUT = ROOT / "revision/droplet_mask/review"
TGT = Path(os.environ.get('COFFEE_CACHE') or Path(os.environ.get('COFFEE_ROOT') or Path(__file__).resolve().parents[2]) / 'cache') / 'e2e_targets'
TW, TH = 320, 240


def poly(mask, w, h):
    m = cv2.resize(mask.astype(np.uint8), (w, h), interpolation=cv2.INTER_NEAREST)
    cs, _ = cv2.findContours(m, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    if not cs:
        return []
    c = cv2.approxPolyDP(max(cs, key=cv2.contourArea), 0.8, True)[:, 0, :]
    return [[int(x), int(y)] for x, y in c]


def one(job):
    k, sid, mdir, q = job
    t, s, r = re.match(r"T(\d)_S(\d+)_(\d)_rep", sid).groups()
    n = f"Table_{t}__Sample_{s}__{r}_rep"
    g = cv2.imread(str(ROOT / "data" / n.replace("__", "/") / "sem.jpg"), 0)
    big = cv2.resize(g, (640, 480), interpolation=cv2.INTER_AREA)
    lo, hi = np.percentile(big, (1, 99))
    big = np.clip((big.astype(np.float32) - lo) * 255 / max(hi - lo, 1), 0, 255).astype(np.uint8)
    cv2.imwrite(str(OUT / "thumbs" / f"{sid}.jpg"), big, [cv2.IMWRITE_JPEG_QUALITY, 78])
    new = np.load(mdir / f"{n}.npz")["drop_hull"]
    old = np.load(TGT / f"{n}.npz")["drop_hull"]
    a_, b_ = new > 0, old > 0
    q = dict(q, iou_old=round(float((a_ & b_).sum() / max((a_ | b_).sum(), 1)), 4), area_new=float(a_.mean()))
    tile = cv2.cvtColor(cv2.resize(big, (TW, TH), interpolation=cv2.INTER_AREA), cv2.COLOR_GRAY2BGR)
    po, pn = poly(old, TW, TH), poly(new, TW, TH)
    if po:
        cv2.polylines(tile, [np.array(po)], True, (0, 255, 255), 1, cv2.LINE_AA)
    if pn:
        cv2.polylines(tile, [np.array(pn)], True, (0, 0, 255), 2, cv2.LINE_AA)
    flag = " hand" if q.get("hand") else (" ?" if q.get("doubt") else "")
    cv2.rectangle(tile, (0, 0), (TW, 17), (0, 0, 0), -1)
    cv2.putText(tile, f"#{k} {sid[:-4]} old{q['iou_old']:.2f}{flag}", (3, 13), cv2.FONT_HERSHEY_SIMPLEX, 0.42, (0, 255, 255), 1, cv2.LINE_AA)
    return k, sid, tile, poly(new, 640, 480), poly(old, 640, 480), q


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--masks", default="revision/droplet_mask/masks")
    a = ap.parse_args()
    qc = json.loads((ROOT / "revision/droplet_mask/qc.json").read_text())
    v2f = ROOT / "revision/droplet_mask/qc_v2.json"
    v2 = json.loads(v2f.read_text()) if v2f.exists() else {}
    doubtf = ROOT / "revision/droplet_mask/doubt.json"
    doubt = set(json.loads(doubtf.read_text())) if doubtf.exists() else set()
    for s, q in qc.items():
        if "v2" in a.masks and s in v2:
            q.update(iou_old=v2[s]["iou_old"], hand=v2[s]["source"] == "hand")
        q["doubt"] = s in doubt
    (OUT / "thumbs").mkdir(parents=True, exist_ok=True)

    def key(s):
        m = re.match(r"T(\d)_S(\d+)_(\d)_rep", s)
        v = qc[s]
        changed = v["iou_old"] < 0.9
        return (not changed, v["iou_old"] if changed else 0, tuple(int(x) for x in m.groups()))

    order = sorted(qc, key=key)
    jobs = [(k, s, ROOT / a.masks, qc[s]) for k, s in enumerate(order, 1)]
    with ProcessPoolExecutor(16) as ex:
        res = list(ex.map(one, jobs))
    index = []
    for sh in range(0, len(res), 42):
        g = [r[2] for r in res[sh:sh + 42]]
        while len(g) % 6:
            g.append(np.zeros((TH, TW, 3), np.uint8))
        rows = []
        for i in range(0, len(g), 6):
            rows.append(np.hstack([np.pad(t, ((1, 1), (1, 1), (0, 0)), constant_values=200) for t in g[i:i + 6]]))
        cv2.imwrite(str(OUT / f"sheet_{sh // 42 + 1:02d}.png"), np.vstack(rows))
    for k, sid, _, pn, po, q in res:
        index.append(dict(n=k, sid=sid, sheet=(k - 1) // 42 + 1, new=pn, old=po, **q))
    (OUT / "index.json").write_text(json.dumps(index))
    print("sheets", (len(res) + 41) // 42, "droplets", len(res), "changed (IoU<0.9)", sum(v["iou_old"] < 0.9 for v in qc.values()))


if __name__ == "__main__":
    main()
