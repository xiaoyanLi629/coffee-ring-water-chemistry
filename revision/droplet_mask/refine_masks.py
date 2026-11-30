#!/usr/bin/env python
"""Pull the network outlines in to the outermost deposit seen in the SEM image.

The network learned from EDS-derived hulls that are systematically too large (heavily blurred EDS signal), so its outlines sit
a roughly constant distance outside the deposit. Per droplet we measure that distance along 360 rays (outermost sustained
dark anomaly, or strongly bright crystal, compared with the bare substrate just outside the outline), fit one offset for the
horizontal and one for the vertical direction to the robust median, and shrink the outline by it. Droplets listed in
manual.json ({sid: [[x, y], ...] in 640x480 coordinates}) take the hand-traced outline instead.
usage (project root): refine_masks.py   -> revision/droplet_mask/masks_v2/*.npz, qc_v2.json
"""
import os
import json
import re
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import cv2
import numpy as np

ROOT = Path(".").resolve()
D = ROOT / "revision/droplet_mask"
NANG = 360
MARGIN = 7.0        # keep this many full-resolution pixels outside the detected deposit edge (conservative: never cut deposit)
SCALE = 2           # work on the half-resolution image (1280 x 960)


def contour_radii(mask):
    m = cv2.resize(mask, (2560 // SCALE, 1920 // SCALE), interpolation=cv2.INTER_LINEAR if False else cv2.INTER_NEAREST)
    cs, _ = cv2.findContours(m, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
    c = max(cs, key=cv2.contourArea)
    mom = cv2.moments(c)
    cx, cy = mom["m10"] / mom["m00"], mom["m01"] / mom["m00"]
    p = c[:, 0, :].astype(np.float64)
    a = np.arctan2(p[:, 1] - cy, p[:, 0] - cx)
    r = np.hypot(p[:, 0] - cx, p[:, 1] - cy)
    o = np.argsort(a)
    ang = np.linspace(-np.pi, np.pi, NANG, endpoint=False)
    R = np.interp(ang, a[o], r[o], period=2 * np.pi)
    return (cx, cy), ang, R


def edge_offsets(img, centre, ang, R):
    """distance (half-res px) from the outline inwards to the outermost deposit along every ray (nan = nothing found)."""
    cx, cy = centre
    h, w = img.shape
    inner, outer = 75, 8
    t_in = np.arange(-inner, outer + 1)                 # relative to R, negative = inside
    t_sub = np.arange(14, 52, 2)                        # substrate band outside the outline
    def sample(t):
        rr = R[:, None] + t[None, :]
        x = (cx + rr * np.cos(ang)[:, None]).astype(np.float32)
        y = (cy + rr * np.sin(ang)[:, None]).astype(np.float32)
        v = cv2.remap(img, x, y, cv2.INTER_LINEAR, borderMode=cv2.BORDER_CONSTANT, borderValue=0).astype(np.float64)
        v[(x < 0) | (y < 0) | (x > w - 1) | (y > h - 1)] = np.nan
        return v
    S = sample(t_sub)
    I = sample(t_in)
    off = np.full(NANG, np.nan)
    for k in range(NANG):
        idx = [(k + d) % NANG for d in range(-12, 13)]
        ref = S[idx].ravel()
        ref = ref[~np.isnan(ref)]
        if len(ref) < 50:
            continue
        med = np.median(ref)
        mad = 1.4826 * np.median(np.abs(ref - med)) + 1
        dark = I[k] < med - max(2.5 * mad, 22.0)
        bright = I[k] > med + max(4.0 * mad, 70.0)
        hit = dark | bright
        run = 0
        for j in range(len(t_in) - 1, -1, -1):          # from outside to inside
            run = run + 1 if hit[j] else 0
            if run >= 5:
                off[k] = -(t_in[j + 4])                 # outermost sample of the sustained run
                break
    return off


def one(job):
    sid, manual = job
    t, s, r = re.match(r"T(\d)_S(\d+)_(\d)_rep", sid).groups()
    n = f"Table_{t}__Sample_{s}__{r}_rep"
    mask = np.load(D / "masks" / f"{n}.npz")["drop_hull"].astype(np.uint8)
    info = dict(source="network", dx=0.0, dy=0.0, tx=0.0, ty=0.0, rays=0.0, spread=0.0)
    if manual == "network":                 # reviewers: the inward correction cut into the deposit, keep the network outline
        m = mask.copy()
        info["source"] = "network-kept"
    elif manual is not None:
        m = np.zeros((448, 448), np.uint8)
        poly = np.array(manual, np.float64) * np.array([448 / 640, 448 / 480])
        cv2.fillPoly(m, [cv2.convexHull(poly.round().astype(np.int32))], 1)
        info["source"] = "hand"
    else:
        g = cv2.imread(str(ROOT / "data" / n.replace("__", "/") / "sem.jpg"), 0)
        img = cv2.medianBlur(cv2.resize(g, (2560 // SCALE, 1920 // SCALE), interpolation=cv2.INTER_AREA), 7)
        centre, ang, R = contour_radii(mask)
        off = edge_offsets(img, centre, ang, R)
        ok = ~np.isnan(off) & (off >= -8) & (off <= 60)
        info["rays"] = float(ok.mean())
        shrink = np.zeros(NANG)
        if ok.mean() >= 0.25:
            c, sn = np.cos(ang), np.sin(ang)
            # offset(angle) = dx cos^2 + dy sin^2 + tx cos + ty sin  (size bias in each direction plus an EDS-SEM shift),
            # fitted by iterated trimming around the model
            A = np.stack([c * c, sn * sn, c, sn], 1)
            use = ok.copy()
            for _ in range(5):
                coef = np.linalg.lstsq(A[use], off[use], rcond=None)[0]
                res = off - A @ coef
                lim = max(5.0, 1.5 * np.median(np.abs(res[ok])))
                use = ok & (np.abs(np.nan_to_num(res, nan=1e6)) <= lim)
                if use.sum() < 40:
                    use = ok
                    break
            fit = A @ coef
            res = off[ok] - fit[ok]
            info.update(dx=float(coef[0] * SCALE), dy=float(coef[1] * SCALE), tx=float(coef[2] * SCALE), ty=float(coef[3] * SCALE),
                        spread=float(np.median(np.abs(res)) * SCALE))
            shrink = np.clip(fit * SCALE - MARGIN, 0, 45) / SCALE
        Rn = np.maximum(R - shrink, 10)
        pts = np.stack([centre[0] + Rn * np.cos(ang), centre[1] + Rn * np.sin(ang)], 1)
        pts = pts * np.array([448 * SCALE / 2560, 448 * SCALE / 1920])
        m = np.zeros((448, 448), np.uint8)
        cv2.fillConvexPoly(m, cv2.convexHull((pts * 16).round().astype(np.int32)), 1, lineType=8, shift=4)
    np.savez_compressed(D / "masks_v2" / f"{n}.npz", drop_hull=m)
    old = np.load((Path(os.environ.get('COFFEE_CACHE') or Path(os.environ.get('COFFEE_ROOT') or Path(__file__).resolve().parents[2]) / 'cache') / 'e2e_targets') / f"{n}.npz")["drop_hull"] > 0
    a, b = m > 0, mask > 0
    info.update(area=float(a.mean()), area_vs_network=float(a.sum() / max(b.sum(), 1)),
                iou_old=float((a & old).sum() / max((a | old).sum(), 1)))
    return sid, info


def main():
    (D / "masks_v2").mkdir(exist_ok=True)
    qc = json.loads((D / "qc.json").read_text())
    mf = D / "manual.json"
    manual = json.loads(mf.read_text()) if mf.exists() else {}
    manual = {(k if k.endswith("_rep") else k + "_rep"): v for k, v in manual.items()}
    with ProcessPoolExecutor(20) as ex:
        res = dict(ex.map(one, [(s, manual.get(s)) for s in qc]))
    (D / "qc_v2.json").write_text(json.dumps(res, indent=0))
    v = [x for x in res.values() if x["source"] == "network"]
    p = lambda k: np.percentile([x[k] for x in v], [5, 25, 50, 75, 95]).round(3)
    print("hand-traced", sum(x["source"] == "hand" for x in res.values()))
    print("measured offset dx (full px) pct", p("dx"), "\ndy", p("dy"), "\nrays with a deposit edge", p("rays"),
          "\nresidual spread", p("spread"), "\narea new/network", p("area_vs_network"))
    print("droplets without enough edge evidence (kept as network):", sum(x["rays"] < 0.25 for x in v))


if __name__ == "__main__":
    main()
