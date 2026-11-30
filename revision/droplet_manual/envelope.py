# Rim chains: extend an outline outward to the outer edge of very dark deposits that straddle it (SEM image only).
import json, sys, cv2, numpy as np
from pathlib import Path
import drop
W = Path(__file__).resolve().parent
REACH_OUT = 40
for i in sys.argv[1:]:
    im = drop.img(i); a = drop.ann(i); poly = np.asarray(a['poly'], float)
    base = np.zeros(im.shape, np.uint8); cv2.fillPoly(base, [np.round(poly).astype(np.int32)], 1)
    g = cv2.GaussianBlur(im, (0, 0), 1.2).astype(float)
    ring_out = (cv2.dilate(base, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (121, 121))) > 0) & (cv2.dilate(base, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (81, 81))) == 0)
    sub = np.median(g[ring_out])                                   # substrate just outside
    dark = (g < sub * 0.55).astype(np.uint8)
    dark = cv2.morphologyEx(dark, cv2.MORPH_OPEN, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5)))
    n, lab, st, _ = cv2.connectedComponentsWithStats(dark, 8)
    near = cv2.dilate(base, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * 22 + 1, 2 * 22 + 1))) > 0
    inner = cv2.erode(base, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (61, 61))) > 0
    keep = np.zeros_like(base)
    for k in range(1, n):
        x, y, w, h, area = st[k]
        comp = lab == k
        if area < 60 or not (comp & near).any() or min(w, h) < 6:
            continue                                               # specks and thin scratches
        keep[comp] = 1
    keep = keep & (cv2.dilate(base, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * REACH_OUT + 1, 2 * REACH_OUT + 1))) > 0)
    M = cv2.moments(base, True); cx, cy = M['m10'] / M['m00'], M['m01'] / M['m00']
    ang = np.linspace(0, 2 * np.pi, 720, endpoint=False)
    rr = np.arange(0, 800, 0.5)
    xs = cx + rr[None, :] * np.cos(ang)[:, None]; ys = cy + rr[None, :] * np.sin(ang)[:, None]
    ok = (xs >= 0) & (xs < 1279) & (ys >= 0) & (ys < 959)
    xi, yi = np.clip(xs.astype(int), 0, 1279), np.clip(ys.astype(int), 0, 959)
    rb = np.array([rr[np.nonzero((base[yi[k], xi[k]] > 0) & ok[k])[0].max()] for k in range(720)])
    union = (base | keep) > 0
    ru = np.array([rr[np.nonzero(union[yi[k], xi[k]] & ok[k] & (rr < rb[k] + REACH_OUT))[0].max()] for k in range(720)])
    ext = ru - rb
    # between neighbouring beads the edge follows the course of the chain: running max, then median and mean smoothing
    roll = lambda v, f, r: f(np.stack([np.roll(v, s) for s in range(-r, r + 1)]), axis=0)
    ext = roll(roll(ext, np.max, 5), np.min, 5)                    # closing over gaps of a few degrees
    ext = roll(ext, np.median, 4); ext = roll(ext, np.mean, 3)
    r = rb + ext
    r = roll(r, np.median, 2)
    new = np.stack([cx + r * np.cos(ang), cy + r * np.sin(ang)], 1)
    new[:, 0] = new[:, 0].clip(0, 1280); new[:, 1] = new[:, 1].clip(0, 960)
    q = cv2.approxPolyDP(new.astype(np.float32), 0.8, True)[:, 0, :]
    out = [[round(float(x), 1), round(float(y), 1)] for x, y in q]
    (W / 'anns' / f'{i}.json').write_text(json.dumps(dict(id=i, poly=out, source=a['source'] + ' + outer envelope of dark rim deposits (SEM threshold)', before=a['poly'])))
    print(i, 'substrate', round(float(sub)), 'mean extension', round(float(ext.mean()), 1), 'max', round(float(ext.max()), 1), drop.describe(out))
