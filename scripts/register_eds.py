#!/usr/bin/env python
"""Per-droplet SEM <-> EDS registration (translation + isotropic scale).

Grid: EDS native grid 758x1010 (H x W); the SEM is resized onto it.
1. Coarse: fit an ellipse to the droplet in the SEM and in the EDS total-signal map;
   scale = sqrt(area ratio), translation = centre difference.
2. Fine: integer shift search (+-R px) maximising the normalised cross-correlation of
   edge-magnitude maps inside a band around the droplet rim.
Result: for each droplet the map  x_sem = s * x_eds + t  (EDS-grid pixel units), saved in
data/derived/eds_registration.json. Use warp_eds_to_sem() to resample EDS maps into the SEM frame.

usage: register_eds.py [--n 12 --fig results/figs/registration_check.png]   (subset + figure)
       register_eds.py --all                                               (all droplets, json)
"""
import argparse, json, sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
import cv2, numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'src'))
from data.constants import ELEMENTS  # noqa
H, W = 758, 1010


def load(rep):
    sem = cv2.resize(cv2.imread(str(rep / 'sem.jpg'), 0), (W, H), interpolation=cv2.INTER_AREA).astype(np.float32)
    eds = np.stack([cv2.resize(cv2.imread(str(rep / f'{e}.jpeg'), 0), (W, H), interpolation=cv2.INTER_AREA).astype(np.float32)
                    for e in ELEMENTS])
    return sem, eds


def fill(mask):
    m = mask.astype(np.uint8)
    n, lab, st, _ = cv2.connectedComponentsWithStats(m, 8)
    if n <= 1:
        return m.astype(bool)
    return lab == 1 + np.argmax(st[1:, cv2.CC_STAT_AREA])


def holes_filled(m):
    m = m.astype(np.uint8) * 255
    ff = m.copy(); h, w = m.shape
    msk = np.zeros((h + 2, w + 2), np.uint8)
    cv2.floodFill(ff, msk, (0, 0), 255)
    return (m | cv2.bitwise_not(ff)) > 0


def eds_mask(eds):
    tot = sum(e / (e.mean() + 1e-6) for e in eds)
    b = cv2.GaussianBlur(tot, (0, 0), 10)
    b8 = cv2.normalize(b, None, 0, 255, cv2.NORM_MINMAX).astype(np.uint8)
    _, bw = cv2.threshold(b8, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    return holes_filled(fill(bw > 0)), tot


def sem_mask(sem):
    """Droplet = region enclosed by the rim. Edge energy (rim crystals, deposit texture) is much higher
    inside/on the droplet than on the smooth substrate, whatever the grey level."""
    g = cv2.GaussianBlur(sem, (0, 0), 1.5)
    gx, gy = cv2.Sobel(g, cv2.CV_32F, 1, 0), cv2.Sobel(g, cv2.CV_32F, 0, 1)
    # suppress horizontal charging streaks: use only the vertical-gradient-dominated part weakly
    en = cv2.GaussianBlur(np.abs(gx) * 0.5 + np.abs(gy), (0, 0), 12)
    b8 = cv2.normalize(en, None, 0, 255, cv2.NORM_MINMAX).astype(np.uint8)
    _, bw = cv2.threshold(b8, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    bw = cv2.morphologyEx(bw, cv2.MORPH_CLOSE, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (25, 25)))
    return holes_filled(fill(bw > 0))


def ellipse(mask):
    cs, _ = cv2.findContours(mask.astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
    c = max(cs, key=cv2.contourArea)
    return cv2.fitEllipse(c), cv2.contourArea(c)


def edge(img, s=2.0):
    g = cv2.GaussianBlur(img, (0, 0), s)
    m = np.hypot(cv2.Sobel(g, cv2.CV_32F, 1, 0), cv2.Sobel(g, cv2.CV_32F, 0, 1))
    return m / (m.mean() + 1e-6)


def warp_to_sem(img, s, tx, ty):
    """Resample an EDS-grid image into the SEM frame given x_sem = s*x_eds + t."""
    M = np.float32([[s, 0, tx], [0, s, ty]])
    return cv2.warpAffine(img, M, (W, H), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_CONSTANT, borderValue=0)


def ncc(a, b, m):
    a, b = a[m], b[m]
    a = a - a.mean(); b = b - b.mean()
    return float((a * b).sum() / (np.sqrt((a * a).sum() * (b * b).sum()) + 1e-9))


def sem_feature(sem):
    """Crystal-ness regardless of polarity: |SEM - local mean|, smoothed. Rim crystals are dark in some
    droplets and bright in others; EDS lights up on both."""
    g = cv2.GaussianBlur(sem, (0, 0), 1.0)
    loc = cv2.GaussianBlur(g, (0, 0), 8)
    f = cv2.GaussianBlur(np.abs(g - loc), (0, 0), 2)
    return f


def eds_feature(eds):
    tot = sum(e / (e.mean() + 1e-6) for e in eds)
    return cv2.GaussianBlur(tot, (0, 0), 2)


def _best_shift(img, tmpl_full, s, border):
    """Warp the EDS feature by scale s about the origin, crop a central template, and find the
    shift maximising normalised cross-correlation against the SEM feature (cv2.matchTemplate)."""
    t = warp_to_sem(tmpl_full, s, 0, 0)
    # the scaled EDS occupies [0, s*W) x [0, s*H); take its central part as template
    y0, x0 = border, border
    y1, x1 = int(min(H, s * H)) - border, int(min(W, s * W)) - border
    tm = t[y0:y1, x0:x1]
    res = cv2.matchTemplate(img, tm, cv2.TM_CCOEFF_NORMED)
    _, mx, _, loc = cv2.minMaxLoc(res)
    return mx, loc[0] - x0, loc[1] - y0, res


def register(rep, B=40):
    sem, eds = load(rep)
    fs, fe = sem_feature(sem), eds_feature(eds)
    # identity score (s=1, t=0)
    tm = fe[B:H - B, B:W - B]
    r0 = cv2.matchTemplate(fs, tm, cv2.TM_CCOEFF_NORMED)
    ident = float(r0[B, B])
    best = (-2, 1.0, 0, 0)
    for s_ in np.arange(0.95, 1.101, 0.01):
        mx, tx, ty, _ = _best_shift(fs, fe, s_, B)
        if mx > best[0]:
            best = (mx, float(s_), tx, ty)
    for s_ in np.arange(best[1] - 0.008, best[1] + 0.0081, 0.002):
        mx, tx, ty, _ = _best_shift(fs, fe, s_, B)
        if mx > best[0]:
            best = (mx, float(s_), tx, ty)
    # second-best peak far from the best one -> ambiguity measure
    _, _, _, res = _best_shift(fs, fe, best[1], B)
    bx, by = best[2] + B, best[3] + B
    r2 = res.copy(); r2[max(0, by - 8):by + 9, max(0, bx - 8):bx + 9] = -1
    second = float(r2.max())
    return dict(rep=str(rep.relative_to(ROOT / 'data')), s=best[1], tx=float(best[2]), ty=float(best[3]),
                ncc_identity=ident, ncc_registered=float(best[0]), ncc_second_peak=second)


def figure(results, path):
    import matplotlib; matplotlib.use('Agg'); import matplotlib.pyplot as plt
    n = len(results)
    fig, axes = plt.subplots(n, 3, figsize=(11, 3.4 * n))
    for k, r in enumerate(results):
        rep = ROOT / 'data' / r['rep']
        sem, eds = load(rep)
        _, tot = eds_mask(eds)
        t = cv2.GaussianBlur(tot, (0, 0), 1.5)
        reg = warp_to_sem(t, r['s'], r['tx'], r['ty'])
        ms = eds_mask(eds)[0]
        ms = warp_to_sem(ms.astype(np.float32), r['s'], r['tx'], r['ty']) > 0.5
        ys, xs = np.nonzero(ms)
        # crop on the rim at the top-right of the droplet
        y0 = int(np.clip(ys.min() + 0.15 * (ys.max() - ys.min()) - 110, 0, H - 220))
        x0 = int(np.clip(xs.max() - 0.12 * (xs.max() - xs.min()) - 110, 0, W - 220))
        sl = (slice(y0, y0 + 220), slice(x0, x0 + 220))
        g = sem[sl] / 255.0
        for j, (img, ttl) in enumerate([(None, 'SEM'), (t, 'before: EDS as is'), (reg, 'after: EDS registered')]):
            ax = axes[k, j]
            if img is None:
                ax.imshow(sem, cmap='gray')
                ax.add_patch(plt.Rectangle((x0, y0), 220, 220, fill=False, ec='r'))
            else:
                e = img[sl]; e = (e / (np.percentile(e, 99.5) + 1e-6)).clip(0, 1)
                ax.imshow(np.dstack([np.maximum(g * 0.6, e), g * 0.6, g * 0.6]))
            ax.set_title(f"{r['rep'] if j == 0 else ttl}" + (f"  s={r['s']:.3f} t=({r['tx']:.1f},{r['ty']:.1f})" if j == 2 else ''), fontsize=7)
            ax.set_xticks([]); ax.set_yticks([])
    plt.tight_layout(); plt.savefig(path, dpi=100)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--all', action='store_true')
    ap.add_argument('--n', type=int, default=12)
    ap.add_argument('--fig', default='results/figs/registration_check.png')
    a = ap.parse_args()
    reps = sorted(ROOT.glob('data/Table_*/Sample_*/*_rep'))
    if not a.all:
        rng = np.random.RandomState(1)
        reps = [reps[i] for i in rng.choice(len(reps), a.n, replace=False)]
    with ProcessPoolExecutor(32) as ex:
        res = list(ex.map(register, reps))
    keys = ['s', 'tx', 'ty', 'ncc_identity', 'ncc_registered', 'ncc_second_peak']
    summ = {k: [round(float(np.percentile([r[k] for r in res], q)), 3) for q in (10, 50, 90)] for k in keys}
    print('percentiles 10/50/90:'); [print(f'  {k:15s} {v}') for k, v in summ.items()]
    if a.all:
        out = ROOT / 'data/derived/eds_registration.json'
        out.parent.mkdir(exist_ok=True)
        out.write_text(json.dumps(dict(grid=[H, W], convention='x_sem = s*x_eds + t (EDS-grid px)', summary=summ, droplets=res), indent=1))
        d = finalize(out)
        print('wrote', out, 'typical', d['typical'], 'fallback', d['n_fallback'])
    else:
        figure(res[:6], ROOT / a.fig)
        for r in res:
            print(f"{r['rep']:28s} s={r['s']:.3f} t=({r['tx']:6.1f},{r['ty']:6.1f}) ncc {r['ncc_identity']:.3f}->{r['ncc_registered']:.3f} (2nd peak {r['ncc_second_peak']:.3f})")


if __name__ == '__main__':
    main()


def finalize(path=ROOT / 'data/derived/eds_registration.json', s_rng=(0.995, 1.03), t_max=20):
    """Choose the transform actually used: the per-droplet fit when it is in the typical range, otherwise
    the median of the typical-range fits (large-scale fits were all ambiguous: best vs second NCC peak < 0.02)."""
    d = json.loads(Path(path).read_text())
    rows = d['droplets']
    ok = [r for r in rows if s_rng[0] <= r['s'] <= s_rng[1] and abs(r['tx']) <= t_max and abs(r['ty']) <= t_max]
    med = dict(s=float(np.median([r['s'] for r in ok])), tx=float(np.median([r['tx'] for r in ok])), ty=float(np.median([r['ty'] for r in ok])))
    for r in rows:
        good = r in ok
        r['use'] = dict(s=r['s'], tx=r['tx'], ty=r['ty']) if good else dict(med)
        r['fallback'] = not good
    d['typical'] = med
    d['n_fallback'] = sum(r['fallback'] for r in rows)
    Path(path).write_text(json.dumps(d, indent=1))
    return d
