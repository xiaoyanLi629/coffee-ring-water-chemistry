#!/usr/bin/env python
"""Extra paper figures: data overview (Section Data), concept figure (Introduction), zoom-in analyses (Section Analyses).

Inputs   data/derived/eds_registration.json, $COFFEE_PRECACHE/448x448_reg_<tag>/<sid>.npz (registered SEM + EDS, written by CoffeeRingDataset),
         $COFFEE_CACHE/e2e_targets/<name>.npz (droplet, salt hot spots, phase targets),
         results/analysis/{examples/*.npz, infer_e2e_v10.npz, droplet_shape.json, tables.json},
         $COFFEE_DATASET_ROOT/metadata/samples.csv
Outputs  manuscript/e2e/figures/fig_{data,intro,zoom}.{pdf,png}; numbers printed to stdout

usage    python scripts/make_figures_extra.py [--only data intro zoom] [--out DIR]
"""
import argparse
import csv
import hashlib
import json
import os
from pathlib import Path

import cv2
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch, Patch, Rectangle, Circle
from matplotlib.lines import Line2D
from scipy import ndimage as ndi

import make_figures as mf   # el_rgb, ex_layers, to_salts, PH_COL, EL_CMAP

ROOT = Path(__file__).resolve().parents[1]
AN = ROOT / 'results/analysis'
SAMPLES = Path(os.environ.get('COFFEE_DATASET_ROOT') or Path(os.environ.get('COFFEE_ROOT') or Path(__file__).resolve().parents[3]).parent / 'CoffeeRing_Crystallization_Dataset') / 'metadata/samples.csv'
TGT = Path(os.environ.get('COFFEE_CACHE') or Path(os.environ.get('COFFEE_ROOT') or Path(__file__).resolve().parents[3]) / 'cache') / 'e2e_targets'
EL = mf.EL; SALTS = mf.SALTS; LEVELS = mf.LEVELS
MM = 1 / 25.4
RC = {'font.family': 'sans-serif', 'font.sans-serif': ['Arial', 'Helvetica', 'Liberation Sans', 'DejaVu Sans'], 'font.size': 6.5,
      'axes.linewidth': 0.6, 'xtick.major.width': 0.6, 'ytick.major.width': 0.6, 'xtick.major.size': 2, 'ytick.major.size': 2,
      'xtick.labelsize': 6, 'ytick.labelsize': 6, 'pdf.fonttype': 42, 'axes.unicode_minus': True, 'mathtext.default': 'regular',
      'axes.spines.top': False, 'axes.spines.right': False}
C_OURS, C_BASE, C_EDS, C_TRAIN = '#0077BB', '#9A9A9A', '#555555', '#D9822B'
C_SALT = ['#3B6FB6', '#228833', '#EE6677']
LEVEL_CM = matplotlib.colormaps.get_cmap('viridis')


# ----------------------------------------------------------------------------------------------------------------- data access
def precache_dir():
    reg = json.loads((ROOT / 'data/derived/eds_registration.json').read_text())
    tag = hashlib.md5(json.dumps({r['rep']: r['use'] for r in reg['droplets']}, sort_keys=True).encode()).hexdigest()[:10]
    return Path(os.environ.get('COFFEE_PRECACHE', str(Path(os.environ.get('COFFEE_CACHE') or Path(os.environ.get('COFFEE_ROOT') or Path(__file__).resolve().parents[3]) / 'cache') / 'pre'))) / f'448x448_reg_{tag}'


def samples():
    rows = list(csv.DictReader(open(SAMPLES)))
    for r in rows:
        r['sid'] = f"T{r['table']}_S{r['sample']}_{r['replicate']}_rep"
        r['salts'] = tuple(float(r[k]) for k in ('NaHCO3_mM', 'CaCl2_mM', 'MgSO4_mM'))
    return rows


def load_droplet(sid):
    """registered SEM (448x448 grey, 0-1), EDS (7x448x448), droplet / salt / phase targets"""
    z = np.load(precache_dir() / f'{sid}.npz')
    sem = z['sem'].astype(np.float32).mean(-1) / 255.0; eds = z['eds'].astype(np.float32).transpose(2, 0, 1)
    t, s, rep = sid.split('_', 2)
    tz = np.load(TGT / f'Table_{t[1:]}__Sample_{s[1:]}__{rep}.npz')
    return sem, eds, tz['drop'].astype(np.uint8), tz['salt'].astype(np.float32) / 255.0, tz['phase'].astype(np.int64)


def square_box(mask, pad=0.56):
    ys, xs = np.nonzero(mask); H, W = mask.shape
    cy, cx = (ys.min() + ys.max()) / 2, (xs.min() + xs.max()) / 2; half = pad * max(np.ptp(ys), np.ptp(xs)) + 4
    half = min(half, cy, cx, H - cy, W - cx)
    return int(cy - half), int(cy + half), int(cx - half), int(cx + half)


def roundness(shape, sid): return shape[sid]['circ'] * shape[sid]['aspect']


def off(ax):
    ax.set_xticks([]); ax.set_yticks([])
    for sp in ax.spines.values(): sp.set_visible(False)


def frame(ax, color, lw=0.6, ls='-'):
    for sp in ax.spines.values(): sp.set_visible(True); sp.set_color(color); sp.set_linewidth(lw); sp.set_linestyle(ls)


def panel(fig, x, y, letter):
    fig.text(x, y, f'({letter})', fontsize=8, fontweight='bold', ha='left', va='top')


def save(fig, out, name):
    fig.savefig(out / f'{name}.pdf'); fig.savefig(out / f'{name}.png', dpi=300); plt.close(fig); print('wrote', name)


# ----------------------------------------------------------------------------------------------------------------- data figure
def mg_denoise(x, drop, mode):
    """Mg tile of Fig. 2b. Mg sits only a few per cent above the substrate background, so the raw map is noise-dominated.
    mode = filter letter (A-I) as below; the same letters J-R apply the filter and show the off-droplet background as black."""
    from skimage.restoration import denoise_tv_chambolle, denoise_nl_means
    u = x / np.percentile(x, 99.9); g = lambda y, s: cv2.GaussianBlur(y, (0, 0), s)
    sig = float(np.median(np.abs(u - cv2.medianBlur(u, 3))) * 1.4826)   # robust per-pixel noise estimate
    k = 'ABCDEFGHI'['ABCDEFGHIJKLMNOPQR'.index(mode) % 9]; bg = mode >= 'J'
    y = {'A': lambda: g(u, 2), 'B': lambda: g(u, 3), 'C': lambda: g(u, 4), 'D': lambda: g(cv2.medianBlur(u, 5), 2),
         'E': lambda: denoise_nl_means(g(u, 1), h=0.6 * sig, patch_size=5, patch_distance=8, fast_mode=True),
         'F': lambda: denoise_nl_means(g(u, 1.5), h=1.0 * sig, patch_size=7, patch_distance=12, fast_mode=True),
         'G': lambda: denoise_tv_chambolle(g(u, 1), weight=0.15), 'H': lambda: g(u, 6),
         'I': lambda: cv2.bilateralFilter(g(u, 1.5), 9, 0.25, 6)}[k]().astype(np.float32)
    lo = float(np.median(y[~ndi.binary_dilation(drop > 0, iterations=15)])) if bg else 0.0
    v = np.clip((y - lo) / max(np.percentile(y[drop > 0], 99.5) - lo, 1e-6), 0, 1) ** 0.8
    return v[..., None] * np.array(matplotlib.colors.to_rgb(EL_DARK['Mg']))


MG_MODE = os.environ.get('FIG2_MG', 'J')   # J: Gaussian sigma=2, off-droplet background as black


def fig_data(out):
    S = samples(); shape = json.loads((AN / 'droplet_shape.json').read_text()); have = {p.stem for p in precache_dir().glob('*.npz')}
    def best(salts):   # roundest replicate of a recipe
        c = [r for r in S if r['salts'] == salts and r['sid'] in have and r['sid'] in shape]
        def ok(sid):   # droplet large enough (some were imaged at lower magnification) and fully inside the frame with a margin
            d = load_droplet(sid)[2]; ys, xs = np.nonzero(d); H, W = d.shape; mg = 0.04 * H
            return d.mean() > 0.12 and ys.min() > mg and xs.min() > mg and ys.max() < H - 1 - mg and xs.max() < W - 1 - mg
        good = {r['sid']: ok(r['sid']) for r in c}
        c.sort(key=lambda r: (good[r['sid']], shape[r['sid']]['round'], roundness(shape, r['sid'])), reverse=True)
        if not good[c[0]['sid']]: return next(r for r in c if r['sid'] == MASK_FAIL[salts])   # every droplet mask of this recipe is broken
        return c[0]
    # recipes whose droplet targets cover only an arc of the rim in all five replicates: replicate picked by eye, shown with a centred crop
    MASK_FAIL = {(1.0, 1.5, 1.0): 'T4_S19_4_rep'}
    grid = [[best(tuple(lv if j == i else 1.0 for j in range(3))) for lv in LEVELS[i]] for i in range(3)]
    feat = next(r for r in S if r['sid'] == 'T3_S3_5_rep')   # rich interior structure: halite dendrites (Cl, Na) inside a gypsum ring (Ca, S)
    nr, nca, ncb = 3, 5, 3
    W_in = 180 * MM; gap, lab, mid, top, bot = 0.035, 0.30, 0.26, 0.30, 0.03
    cell = (W_in - lab - mid - 0.02 - (nca - 1 + ncb - 1) * gap) / (nca + ncb)
    H_in = top + nr * cell + (nr - 1) * gap + bot
    with plt.rc_context(RC):
        fig = plt.figure(figsize=(W_in, H_in))
        wa = nca * cell + (nca - 1) * gap; wb = ncb * cell + (ncb - 1) * gap
        x0b = lab + wa + mid
        ga = fig.add_gridspec(nr, nca, left=lab / W_in, right=(lab + wa) / W_in, top=1 - top / H_in, bottom=bot / H_in, wspace=gap / cell, hspace=gap / cell)
        gb = fig.add_gridspec(nr, ncb, left=x0b / W_in, right=(x0b + wb) / W_in, top=1 - top / H_in, bottom=bot / H_in, wspace=gap / cell, hspace=gap / cell)
        for i in range(3):
            for j, r in enumerate(grid[i]):
                sem, eds, drop, _, _ = load_droplet(r['sid']); y0, y1, x0, x1 = (14, 424, 12, 422) if r['sid'] in MASK_FAIL.values() else square_box(drop)
                a = fig.add_subplot(ga[i, j]); a.imshow(sem[y0:y1, x0:x1], cmap='gray', vmin=0, vmax=1, interpolation='lanczos'); off(a)
                lv = LEVELS[i][j]
                a.text(0.04, 0.96, f'{lv:g} mM', transform=a.transAxes, fontsize=5.6, color='white', va='top', ha='left',
                       bbox=dict(boxstyle='round,pad=0.15', fc=C_SALT[i], ec='none', alpha=0.9))
                if j == 0:
                    a.set_ylabel(SALTS[i], fontsize=6.8, labelpad=3, color=C_SALT[i], fontweight='bold')
                    for sp in a.spines.values(): sp.set_visible(False)
        # (b) one droplet: SEM, seven registered EDS maps, salt hot spots
        sem, eds, drop, salt, _ = load_droplet(feat['sid']); y0, y1, x0, x1 = square_box(drop); cr = lambda im: im[y0:y1, x0:x1]
        tiles = [('SEM', np.repeat(sem[..., None], 3, -1))] + [(e, eds_dark(eds[k], e, ref_mask=drop)) for k, e in enumerate(EL)] + \
                [('salt hot spots', np.clip(salt, 0, 1)[..., None] * (drop[..., None] > 0) * np.array([1.0, 0.25, 0.75]))]
        # Mg: azimuthal average (the per-pixel signal is ~6% above the substrate background here), from background (black) to its maximum
        tiles = [(n_, mg_denoise(eds[3].astype(np.float32), drop, MG_MODE) if n_ == 'Mg' else im_) for n_, im_ in tiles]
        for n, (name, im) in enumerate(tiles):
            a = fig.add_subplot(gb[n // 3, n % 3]); a.imshow(np.clip(cr(im), 0, 1), interpolation='lanczos'); off(a); frame(a, '#444444', 0.4)
            col = EL_DARK[name] if name in EL else ('white' if name == 'SEM' else '#FF66C4')
            a.text(0.04, 0.96, 'hot spots' if name == 'salt hot spots' else name, transform=a.transAxes, fontsize=5.8 if name in EL else 5.4,
                   va='top', ha='left', color=col, fontweight='bold' if name in EL else 'normal',
                   bbox=dict(boxstyle='round,pad=0.12', fc='black', ec='none', alpha=0.6))
        fig.text(lab / W_in, 1 - 0.07 / H_in, 'One salt varied, the other two at 1 mM (roundest replicate)', fontsize=6.5, va='top')
        fig.text(x0b / W_in, 1 - 0.07 / H_in, f"Registered EDS maps of one droplet ({feat['salts'][0]:g} / {feat['salts'][1]:g} / {feat['salts'][2]:g} mM)", fontsize=6.5, va='top')
        panel(fig, 0.02 / W_in, 1 - 0.04 / H_in, 'a'); panel(fig, (x0b - 0.2) / W_in, 1 - 0.04 / H_in, 'b')
        save(fig, out, 'fig_data')
    print('fig_data grid', [[r['sid'] for r in row] for row in grid], 'feature', feat['sid'])


# ----------------------------------------------------------------------------------------------------------------- intro figure
def pick_example(kind='good'):
    shape = json.loads((AN / 'droplet_shape.json').read_text()); best = None
    for p in sorted((AN / 'examples').glob('*.npz')):
        if str(np.load(p)['kind']) == kind and shape[p.stem]['round'] and (best is None or roundness(shape, p.stem) > roundness(shape, best.stem)): best = p
    return best


def crystal_crop(z, Wc=112, by_count=False):
    """window with the most grown crystal area, or (by_count) with the most crystal regions, so that one large crystal does not fill it"""
    if by_count:
        ids = np.unique(z['grown']); ids = ids[ids > 0]; pts = np.zeros(z['grown'].shape, np.float32)
        for cy, cx in ndi.center_of_mass(np.ones_like(z['grown']), z['grown'], ids): pts[int(cy), int(cx)] = 1
        dens = ndi.uniform_filter(pts, Wc)
        dens[~ndi.binary_erosion(z['drop_true'] > 0, iterations=int(Wc * 0.45))] = 0   # keep the window on the droplet, not across its edge
        big = np.isin(z['grown'], np.where(np.bincount(z['grown'].ravel()) > 0.05 * Wc * Wc)[0][1:])   # no window on one oversized crystal
        dens[ndi.binary_dilation(big, iterations=Wc // 2)] = 0
    else: dens = ndi.uniform_filter((z['grown'] > 0).astype(np.float32), Wc); dens[:Wc // 2] = dens[-Wc // 2:] = 0; dens[:, :Wc // 2] = dens[:, -Wc // 2:] = 0
    cy, cx = np.unravel_index(dens.argmax(), dens.shape); return cy - Wc // 2, cx - Wc // 2, Wc


EL_DARK = {'C': '#E6E6E6', 'Ca': '#FF4D6D', 'Cl': '#3DDC84', 'Mg': '#B388FF', 'Na': '#4DA3FF', 'O': '#FF9F40', 'S': '#FFE14D'}


def eds_dark(x, el, s=2.0, ref_mask=None):
    """EDS map on black, as on the instrument: smoothed, scaled to the 99.5th percentile (inside ref_mask if given), black -> element colour"""
    x = cv2.GaussianBlur(np.asarray(x, np.float32), (0, 0), s)
    hi = np.percentile(x[ref_mask > 0] if ref_mask is not None and (ref_mask > 0).any() else x, 99.5)
    v = np.clip(x / max(hi, 1e-6), 0, 1) ** 0.8
    return v[..., None] * np.array(matplotlib.colors.to_rgb(EL_DARK[el]))


INTRO_SID = os.environ.get('FIG1_SID', 'T3_S21_2_rep')   # round, representative pattern (dark ring band, interior crystal field) and well predicted; outputs from scripts/e2e_examples_extra.py


INTRO_CROP = {'T3_S21_2_rep': (88, 108)}   # zoom window picked by eye: rim edge with gypsum, dark ring band and interior crystal field


def fig_intro(out):
    """overview of the project on one real test droplet: sample -> drying -> SEM image -> one network with checkable intermediate
    outputs (each with its EDS reference and loss, training only) -> concentrations"""
    z = dict(np.load(AN / 'examples_extra' / f'{INTRO_SID}.npz')); z['sem'] = mf.sem_stretch(z['sem']); L = mf.ex_layers(z); g = L['sem']
    _, _, _, _, ph_t = load_droplet(INTRO_SID)
    mm = (L['dp'] > 0) | (L['dt'] > 0); by0, by1, bx0, bx1 = square_box(mm.astype(np.uint8), 0.55); full = lambda im: im[by0:by1, bx0:bx1]
    y0c, x0c, Wc = INTRO_CROP[INTRO_SID] + (96,) if INTRO_SID in INTRO_CROP else crystal_crop(z, 96, by_count=True); crop = lambda im: im[y0c:y0c + Wc, x0c:x0c + Wc]
    # step 1 with the radial frame (r = 0.5, 0.85 of the predicted droplet), step-3 references from EDS
    d1 = (L['drop'] * 255).astype(np.uint8).copy(); rr = z['rmap'].astype(np.float32)
    for lv in (0.5, 0.85):
        cnt, _ = cv2.findContours(((rr < lv) & (L['dp'] > 0)).astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE); cv2.drawContours(d1, cnt, -1, (255, 255, 255), 1)
    cy, cx = ndi.center_of_mass(L['dp']); cv2.circle(d1, (int(cx), int(cy)), 3, (255, 255, 255), -1)
    ref_inst, _ = ndi.label((z['salt'].astype(np.float32) > 0.5) & (z['drop_true'] > 0)); rng = np.random.default_rng(1)
    col = rng.uniform(0.3, 1, (ref_inst.max() + 1, 3)); ref_reg = g.copy(); m_ = ref_inst > 0; ref_reg[m_] = 0.3 * g[m_] + 0.7 * col[ref_inst[m_]]
    ref_ph = g.copy(); m_ = (ph_t >= 0) & (ph_t < 3); ref_ph[m_] = 0.25 * g[m_] + 0.75 * mf.PH_COL[ph_t[m_]]
    drop_ref = np.where(z['drop_true'][..., None] > 0, np.array([0.15, 0.6, 0.55]) * 0.55 + 0.45 * g, g)
    sem_box = (g * 255).astype(np.uint8).copy(); cv2.rectangle(sem_box, (x0c, y0c), (x0c + Wc, y0c + Wc), (255, 200, 0), 3)
    W_in, H_in = 180 * MM, 2.42
    with plt.rc_context(RC):
        fig = plt.figure(figsize=(W_in, H_in)); fx = lambda x: x / W_in; fy = lambda y: y / H_in
        ov = fig.add_axes([0, 0, 1, 1]); ov.set_xlim(0, W_in); ov.set_ylim(0, H_in); ov.axis('off')
        def img(x, y, w, im, border=None, lw=0.6, ls='-', z_=1):
            a = fig.add_axes([fx(x), fy(y), fx(w), fy(w)], zorder=z_); a.imshow(np.clip(im, 0, 1), interpolation='lanczos'); off(a)
            if border: frame(a, border, lw, ls)
            return a
        def arrow(x0, y0, x1, y1, color='#444444', ls='-', lw=0.9, ms=7):
            ov.add_patch(FancyArrowPatch((x0, y0), (x1, y1), arrowstyle='-|>', mutation_scale=ms, color=color, lw=lw, ls=ls, shrinkA=0, shrinkB=0))
        def fan(x, y, w, ims, labels=None):   # stack of maps, back to front, each shifted right and down
            k = len(ims); s = w * 0.62; dx = (w - s) / (k - 1)
            for i, im in enumerate(ims):
                a = img(x + i * dx, y + (k - 1 - i) * dx, s, im, border='#888888', lw=0.4, z_=2 + i)
                if labels: a.text(0.05, 0.93, labels[i], transform=a.transAxes, fontsize=4.6, color=EL_DARK[labels[i]], va='top', fontweight='bold')
        yH = 2.2   # column headers
        def head(x, t, color='#222222', sub=None):
            ov.text(x, yH, t, ha='center', va='bottom', fontsize=6.8, fontweight='bold', color=color)
            if sub: ov.text(x, yH - 0.02, sub, ha='center', va='top', fontsize=5.5, color='#666666')
        # ---- column 1: sample preparation (vial with the dissolved salts above, drying droplet in cross-section below)
        rng1 = np.random.default_rng(3)
        vx, vw, vy, vh = 0.08, 0.40, 1.32, 0.56
        water = Rectangle((vx, vy), vw, vh * 0.74, fc='#CFE6F5', ec='none', zorder=2); ov.add_patch(water)
        body = FancyBboxPatch((vx, vy), vw, vh, boxstyle='round,pad=0,rounding_size=0.07', fc='#F7FBFE', ec='#4F7FA8', lw=1.0, zorder=1)
        ov.add_patch(body); water.set_clip_path(body)
        ov.add_patch(FancyBboxPatch((vx, vy), vw, vh, boxstyle='round,pad=0,rounding_size=0.07', fc='none', ec='#4F7FA8', lw=1.0, zorder=4))
        xm = np.linspace(vx, vx + vw, 50); ov.plot(xm, vy + vh * 0.74 + 0.02 * ((xm - vx - vw / 2) / (vw / 2)) ** 4, color='#4F7FA8', lw=0.6, zorder=3)
        ov.plot([vx + 0.04] * 2, [vy + 0.1, vy + vh - 0.06], color='white', lw=1.6, alpha=0.9, solid_capstyle='round', zorder=3)   # glass highlight
        ov.add_patch(FancyBboxPatch((vx + 0.04, vy + vh), vw - 0.08, 0.09, boxstyle='round,pad=0,rounding_size=0.015', fc='#3F4A57', ec='none', zorder=4))
        for k in range(7): ov.plot([vx + 0.07 + k * (vw - 0.14) / 6] * 2, [vy + vh + 0.015, vy + vh + 0.075], color='#6B7785', lw=0.5, zorder=5)
        # ions: cation filled, anion open, coloured by the salt they come from
        ions = [(0, 1, 6), (0, 0, 6), (1, 1, 4), (1, 0, 8), (2, 1, 4), (2, 0, 4)]
        for si, cat, n in ions:
            for _ in range(n):
                ov.add_patch(Circle((vx + 0.07 + rng1.uniform(0, vw - 0.14), vy + 0.07 + rng1.uniform(0, vh * 0.74 - 0.13)), 0.018,
                                    fc=C_SALT[si] if cat else 'white', ec=C_SALT[si], lw=0.6, zorder=3))
        for k, (nm, ion) in enumerate(zip(SALTS, ['Na$^+$ + HCO$_3^-$', 'Ca$^{2+}$ + 2 Cl$^-$', 'Mg$^{2+}$ + SO$_4^{2-}$'])):
            yy = 1.94 - k * 0.175
            ov.text(vx + vw + 0.07, yy, nm, ha='left', va='center', fontsize=6.0, color=C_SALT[k], fontweight='bold')
            ov.text(vx + vw + 0.07, yy - 0.08, ion, ha='left', va='center', fontsize=4.6, color='#555555')
        ov.text(vx + vw + 0.07, 1.42, '0.25–2 mM each,\nMgCl$_2$ 0.25 mM', ha='left', va='top', fontsize=4.6, color='#333333', linespacing=1.0)
        head(0.6, 'Water sample', sub='3 salts, 125 recipes')
        # droplet in cross-section: spherical cap pinned on the substrate
        x2, R, base, hd = 0.6, 0.5, 0.44, 0.36
        Rs = (R ** 2 + hd ** 2) / (2 * hd); cyc = base + hd - Rs
        xx_ = np.linspace(-R, R, 200); yy_ = cyc + np.sqrt(Rs ** 2 - xx_ ** 2)
        ov.add_patch(Rectangle((x2 - R - 0.1, base - 0.075), 2 * R + 0.2, 0.075, fc='#B9BFC6', ec='#8C949C', lw=0.5, hatch='//////', zorder=1))
        ov.text(x2 + R + 0.09, base - 0.0375, 'Al', ha='right', va='center', fontsize=4.6, color='#333333', zorder=6,
                bbox=dict(boxstyle='round,pad=0.08', fc='#B9BFC6', ec='none'))
        ov.fill_between(x2 + xx_, base, yy_, color='#D3E9F7', ec='#4F7FA8', lw=1.0, zorder=2)
        ov.fill_between(x2 + xx_, base, base + (yy_ - base) * 0.35, color='#BCDDF2', lw=0, zorder=2)
        # solute: sparse in the bulk, accumulating at the contact line (ring deposit)
        for _ in range(26):
            u = rng1.uniform(-0.85, 0.85); h = cyc + np.sqrt(Rs ** 2 - (u * R) ** 2) - base
            ov.add_patch(Circle((x2 + u * R, base + rng1.uniform(0.04, 0.8) * h), 0.011, fc=C_SALT[rng1.integers(3)], ec='none', alpha=0.85, zorder=3))
        for sgn in (-1, 1):
            for _ in range(9):
                u = sgn * (1 - abs(rng1.normal(0, 0.035))) * 0.97; ov.add_patch(Circle((x2 + u * R, base + 0.012 + abs(rng1.normal(0, 0.012))), 0.012,
                                                                                    fc=C_SALT[rng1.integers(3)], ec='none', zorder=3))
            ov.add_patch(FancyArrowPatch((x2 + sgn * 0.05, base + 0.15), (x2 + sgn * (R - 0.09), base + 0.035), arrowstyle='-|>', mutation_scale=5,
                                         color='#1F5A85', lw=0.8, connectionstyle=f'arc3,rad={0.25 * sgn}', zorder=4))
            ov.plot(x2 + sgn * R, base, marker='^', ms=3.6, color='#333333', zorder=5)
        ov.text(x2, base + 0.205, 'capillary flow', ha='center', va='center', fontsize=4.6, color='#1F5A85', zorder=5,
                bbox=dict(boxstyle='round,pad=0.08', fc='#D3E9F7', ec='none', alpha=0.9))
        # evaporative flux along the surface normal, strongest towards the pinned contact line
        for sv in (-0.93, -0.72, -0.4, 0.0, 0.4, 0.72, 0.93):
            px, py = sv * R, cyc + np.sqrt(Rs ** 2 - (sv * R) ** 2); nx, ny = px / Rs, (py - cyc) / Rs
            Lf = 0.05 * min((1 - sv ** 2 + 0.02) ** -0.5, 3.2)
            ov.add_patch(FancyArrowPatch((x2 + px + 0.02 * nx, py + 0.02 * ny), (x2 + px + (0.02 + Lf) * nx, py + (0.02 + Lf) * ny), arrowstyle='-|>',
                                         mutation_scale=4.5, color='#7FA7C9', lw=0.75, zorder=4))
        ov.text(x2, base + hd + 0.12, 'evaporation (fastest at the edge)', ha='center', va='bottom', fontsize=4.8, color='#4F7FA8')
        arrow(vx + vw / 2, vy - 0.03, vx + vw / 2, base + hd + 0.27, ms=5.5, lw=0.8)
        ov.text(vx + vw / 2 + 0.05, (vy + base + hd + 0.24) / 2, 'drop and dry', ha='left', va='center', fontsize=4.6, color='#444444')
        ov.text(x2, base - 0.11, 'salts form a ring at the pinned\nedge ($\\blacktriangle$, coffee-ring effect);\ndried at 23–26 °C, 45–50% RH', ha='center', va='top',
                fontsize=4.7, color='#555555', linespacing=1.1)
        # ---- column 2: SEM image with the zoom window, and the zoom
        x3, w3 = 1.27, 1.0
        arrow(x2 + R + 0.06, base + 0.2, x3 - 0.04, 1.3)
        img(x3, 1.0, w3, full(sem_box / 255.0), border='#444444')
        img(x3 + 0.12, 0.08, 0.7, crop(g), border='#B58900', lw=0.9)
        ov.text(x3 + 0.12 + 0.72, 0.42, 'zoom\n(box)', ha='left', va='center', fontsize=5.2, color='#8A6A00', linespacing=1.0)
        ov.plot([x3 + 0.45, x3 + 0.47], [1.0, 0.79], color='#B58900', lw=0.6)
        head(x3 + w3 / 2, 'SEM image', sub='test-time input only')
        # ---- column 3: the network
        x4, w4 = 2.38, 3.5; bw, gp = 0.5, 0.08
        arrow(x3 + w3 + 0.03, 1.44, x4 - 0.03, 1.44)
        ov.add_patch(FancyBboxPatch((x4, 0.04), w4, 2.0, boxstyle='round,pad=0,rounding_size=0.06', fc='#EEF5FB', ec=C_OURS, lw=0.9))
        head(x4 + w4 / 2, 'One network, trained end to end', color=C_OURS, sub='each intermediate output has its own reference and loss')
        yo = 1.2; xs = [x4 + 0.1 + k * (bw + gp) for k in range(5)]
        steps = [('1 Droplet', 'mask, centre,\nradial frame r'), ('2 Element maps', '7 elements\n(C Ca Cl Mg Na O S)'), ('3a Seeds', 'crystal\ncentres'),
                 ('3b Regions', 'differentiable\nregion growth'), ('3c Phases', 'gypsum / halite\n/ other')]
        for k, (xx, (t_, sub)) in enumerate(zip(xs, steps)):
            ov.text(xx + bw / 2, yo + bw + 0.1, t_, ha='center', va='bottom', fontsize=6.0, color=C_OURS, fontweight='bold')
            ov.text(xx + bw / 2, yo - 0.03, sub, ha='center', va='top', fontsize=4.9, color='#444444', linespacing=1.0)
            if k < 4: arrow(xx + bw + 0.012, yo + bw / 2, xx + bw + gp - 0.012, yo + bw / 2, color=C_OURS, lw=0.7, ms=4.5)
        img(xs[0], yo, bw, full(d1 / 255.0), border=C_OURS, lw=0.5)
        fan(xs[1], yo, bw, [full(eds_dark(z['maps'][k], e, ref_mask=L['dp'])) for k, e in enumerate(EL)])
        for k, key in enumerate(['seeds', 'regions', 'phase']): img(xs[2 + k], yo, bw, crop(L[key]), border='#B58900', lw=0.7)
        # EDS references (training only)
        yr, br = 0.3, 0.42
        ov.add_patch(FancyBboxPatch((x4 + 0.06, 0.1), xs[4] + bw - x4 + 0.02, 0.72, boxstyle='round,pad=0,rounding_size=0.04', fc='white', ec=C_TRAIN, lw=0.8, ls=(0, (3, 1.5))))
        ov.text(x4 + 0.12, 0.79, 'EDS references of the same residue (training only)', ha='left', va='top', fontsize=5.4, color=C_TRAIN, fontweight='bold')
        refs = [full(drop_ref), None, crop(np.clip(z['salt'].astype(np.float32), 0, 1)[..., None] * (z['drop_true'][..., None] > 0) * np.array([1.0, 0.25, 0.75])), crop(ref_reg), crop(ref_ph)]
        losses = ['$\\mathcal{L}_{drop}$', '$\\mathcal{L}_{map}$', '$\\mathcal{L}_{seed}$', '$\\mathcal{L}_{grow}$', '$\\mathcal{L}_{phase}$']
        names = ['droplet', 'EDS maps', 'salt hot spots', 'crystal instances', 'phase labels']
        for k, xx in enumerate(xs):
            xr = xx + (bw - br) / 2
            if refs[k] is None: fan(xr, yr, br, [full(eds_dark(z['eds'][kk], e, ref_mask=z['drop_true'])) for kk, e in enumerate(EL)])
            else: img(xr, yr, br, refs[k], border=C_TRAIN, lw=0.6)
            ov.text(xx + bw / 2, yr - 0.03, names[k], ha='center', va='top', fontsize=4.9, color='#555555')
            ov.text(xx + bw / 2, 0.14, losses[k], ha='center', va='center', fontsize=6.2, color=C_TRAIN)
            arrow(xx + bw / 2, yr + br + 0.08, xx + bw / 2, yo - 0.22, color=C_TRAIN, ls=(0, (2, 1.2)), lw=0.7, ms=4.5)
        # step 4: gated attention over crystal regions
        x6 = xs[4] + bw + 0.18; w6 = x4 + w4 - x6 - 0.1
        arrow(xs[4] + bw + 0.012, yo + bw / 2, x6 - 0.02, yo + bw / 2, color=C_OURS, lw=0.7, ms=4.5)
        ov.text(x6 + w6 / 2, yo + bw + 0.1, '4 Head', ha='center', va='bottom', fontsize=6.0, color=C_OURS, fontweight='bold')
        att, pi = z['att'], z['pi']; top = np.argsort(att)[::-1][:14]
        a = fig.add_axes([fx(x6), fy(yo + 0.02), fx(w6), fy(bw - 0.04)])
        a.bar(np.arange(len(top)), att[top] / att[top].max(), color=[mf.PH_COL[np.argmax(pi[i])] for i in top], width=0.8)
        a.set_xticks([]); a.set_yticks([]); a.set_ylim(0, 1.05)
        for sp in ['top', 'right']: a.spines[sp].set_visible(False)
        ov.text(x6 + w6 / 2, yo - 0.03, 'gated attention\nover crystals\n+ maps, rings,\nSEM features', ha='center', va='top', fontsize=4.6, color='#444444', linespacing=1.0)
        ov.text(x6 + w6 / 2, 0.47, 'recipe\n(mM)', ha='center', va='center', fontsize=5.2, color='#555555')
        ov.text(x6 + w6 / 2, 0.14, '$\\mathcal{L}_{conc}$', ha='center', va='center', fontsize=6.2, color=C_TRAIN)
        arrow(x6 + w6 / 2, 0.56, x6 + w6 / 2, yo - 0.42, color=C_TRAIN, ls=(0, (2, 1.2)), lw=0.7, ms=4.5)
        for k, nm in enumerate(mf.PH):
            ov.add_patch(Rectangle((xs[2] + k * 0.56, 1.98 - 0.02), 0.07, 0.05, fc=mf.PH_COL[k], ec='none'))
            ov.text(xs[2] + k * 0.56 + 0.09, 1.985, nm, ha='left', va='center', fontsize=5.2, color='#333333')
        # ---- column 4: the head predicts seven element concentrations; the three salts and the hardness follow from them
        x7 = x4 + w4 + 0.12; w7 = W_in - x7 - 0.04
        arrow(x4 + w4 + 0.02, yo + bw / 2, x7 - 0.02, yo + bw / 2, color=C_OURS)
        pe, te = z['conc_single'].astype(float), z['target'].astype(float)
        pr, tr = mf.to_salts(pe)[0], mf.to_salts(te)[0]
        def hbars(y_top, y_bot, names, cols, p_, t_, xmax, ticks, title):
            a = fig.add_axes([fx(x7 + 0.2), fy(y_bot), fx(w7 - 0.2 - 0.36), fy(y_top - y_bot)])
            n = len(names); yy = np.arange(n)[::-1]
            a.barh(yy, p_, height=0.62, color=cols, alpha=0.9)
            for y_, t__ in zip(yy, t_): a.plot([t__, t__], [y_ - 0.42, y_ + 0.42], color='#222222', lw=0.8)
            a.set_xlim(0, xmax); a.set_ylim(-0.6, n - 0.4); a.set_yticks(yy); a.set_yticklabels(names, fontsize=5.2)
            for tl, c in zip(a.get_yticklabels(), cols): tl.set_color(c); tl.set_fontweight('bold')
            a.set_xticks(ticks); a.tick_params(axis='x', labelsize=4.6, length=1.5, pad=1); a.tick_params(axis='y', length=0, pad=1.5)
            for y_, p__, t__ in zip(yy, p_, t_): a.text(xmax * 1.03, y_, f'{p__:.2f} ({t__:g})', va='center', ha='left', fontsize=4.5, color='#333333', clip_on=False)
            ov.text(x7, y_top + 0.03, title, ha='left', va='bottom', fontsize=5.3, color='#222222', fontweight='bold')
        xm_el = max(4.5, 1.08 * max(pe.max(), te.max())); hbars(2.0, 1.14, EL, ['#8C8C8C' if e == 'C' else matplotlib.colors.to_hex(np.array(matplotlib.colors.to_rgb(EL_DARK[e])) * 0.8) for e in EL], pe, te, xm_el, [0, 2, 4] if xm_el < 6 else [0, 5, 10],
              'Elements (mM)')
        hbars(0.88, 0.5, SALTS, C_SALT, pr, tr, 2.2, [0, 1, 2], 'Salts (mM)')
        hd_p, hd_t = (pe[1] + pe[3]) * 100.09, (te[1] + te[3]) * 100.09
        cls = lambda h: 'soft' if h < 60 else 'moderately hard' if h < 120 else 'hard' if h < 180 else 'very hard'
        ov.text(x7, 0.3, 'Hardness', ha='left', va='bottom', fontsize=5.3, color='#222222', fontweight='bold')
        ov.text(x7, 0.27, f'{hd_p:.0f} mg/L CaCO$_3$ (true {hd_t:.0f})\n{cls(hd_p)}', ha='left', va='top', fontsize=4.6, color='#333333', linespacing=1.1)
        ov.text(x7, 0.03, 'bar: predicted, line: true', ha='left', va='bottom', fontsize=4.5, color='#666666')
        head(x7 + w7 / 2, 'Outputs')
        save(fig, out, 'fig_intro')
    print('fig_intro', INTRO_SID, 'pred', np.round(pr, 2), 'true', tr)


# ----------------------------------------------------------------------------------------------------------------- zoom-in analyses
def best_window(score, W, valid=None):
    """top-left corner of the W x W window with the largest summed score (window fully inside the image)"""
    d = ndi.uniform_filter(score.astype(np.float32), W); h = W // 2
    d[:h] = d[-h:] = 0; d[:, :h] = d[:, -h:] = 0
    if valid is not None: d[~valid] = 0
    cy, cx = np.unravel_index(d.argmax(), d.shape); return int(cy - h), int(cx - h), float(d.max())


def seed_match(z):
    """reference hot-spot instances (salt > 0.5 inside the true droplet, >= 3 px) and whether a predicted seed falls on each (2 px tolerance)"""
    ref, n = ndi.label((z['salt'].astype(np.float32) > 0.5) & (z['drop_true'] > 0))
    sz = np.bincount(ref.ravel()); ref[np.isin(ref, np.where(sz < 3)[0])] = 0
    inst = z['inst']; ids = np.unique(inst); ids = ids[ids > 0]
    cen = np.array(ndi.center_of_mass(np.ones_like(inst), inst, ids)).round().astype(int) if len(ids) else np.zeros((0, 2), int)
    seedmap = np.zeros(ref.shape, bool); seedmap[cen[:, 0], cen[:, 1]] = True
    hit = set(np.unique(ref[ndi.binary_dilation(seedmap, iterations=2)])) - {0}
    return ref, hit, cen


def fig_zoom(out):
    exs = {p.stem: np.load(p) for p in sorted((AN / 'examples').glob('*.npz'))}
    W = 96; NUMS = {}
    # (a) rim gypsum, (b) interior halite: the example and window with the most predicted pixels of that phase in that radial zone
    def pick(phase, zone):
        best = None
        for s, z in exs.items():
            r = z['rmap'].astype(np.float32); sc = (z['gphase'] == phase) & zone(r) & (z['dp'].astype(np.float32) > 0.5)
            y, x, v = best_window(sc, W)
            if best is None or v > best[3]: best = (s, y, x, v)
        return best
    A = pick(0, lambda r: r > 0.8); B = pick(1, lambda r: r < 0.75)
    # (c) seeds against reference hot spots: the window with the most reference instances
    best = None
    for s, z in exs.items():
        ref, hit, cen = seed_match(z); y, x, v = best_window(ref > 0, 64)
        if best is None or v > best[3]: best = (s, y, x, v)
    Cc = best
    # (d) attention: the example with the most grown regions among the round 'good' ones
    shape = json.loads((AN / 'droplet_shape.json').read_text())
    Dd = max([s for s, z in exs.items() if shape[s]['round'] and str(z['kind']) == 'good'], key=lambda s: exs[s]['grown'].max())
    I = np.load(AN / 'infer_e2e_v10.npz'); Tg = I['target']; pp, pt = I['prof_pred'], I['prof_true']
    S = {r['sid']: r for r in samples()}; mode = np.array([S[s]['sem_signal'] for s in I['sample_id']])
    with plt.rc_context(RC):
        W_in = 180 * MM; H_in = 6.54
        fig = plt.figure(figsize=(W_in, H_in)); fx = lambda x: x / W_in; fy = lambda y: y / H_in
        cell, gp = 1.0, 0.03; xa = 0.05; Y1, Y2 = 5.13, 3.71
        def tile(x, y, im, title=None, border=None):
            a = fig.add_axes([fx(x), fy(y), fx(cell), fy(cell)]); a.imshow(np.clip(im, 0, 1), interpolation='lanczos'); off(a)
            if border: frame(a, border, 0.6)
            if title: a.set_title(title, fontsize=6.0, pad=2, linespacing=1.0)
            return a
        def group_title(x, y, text, letter):
            fig.text(fx(x), fy(y + cell + 0.25), f'({letter})', fontsize=8, fontweight='bold', va='bottom')
            fig.text(fx(x + 0.24), fy(y + cell + 0.26), text, fontsize=6.8, va='bottom')
        def grey(z): g = mf.sem_stretch(z['sem']); return np.repeat(g[..., None], 3, -1)
        def phase_img(z):
            g = grey(z); m = z['gphase'] >= 0; o = g.copy(); o[m] = 0.25 * g[m] + 0.75 * mf.PH_COL[z['gphase'][m]]; return o
        def plot_ax(x, y, w, h, letter, title):
            a = fig.add_axes([fx(x), fy(y), fx(w), fy(h)]); a.set_title(title, fontsize=6.4, pad=3)
            fig.text(fx(x - 0.4), fy(y + h + 0.3), f'({letter})', fontsize=8, fontweight='bold', va='top'); return a
        # ---- row 1: (a) rim gypsum, (b) interior halite
        x = xa
        for letter, (s, y0, x0, _), el, ttl in [('a', A, 6, 'Rim: predicted gypsum on EDS S'), ('b', B, 2, 'Interior: predicted halite on EDS Cl')]:
            z = exs[s]; cr = lambda im: im[y0:y0 + W, x0:x0 + W]; ek = EL[el]
            group_title(x, Y1, ttl, letter)
            tile(x, Y1, cr(grey(z)), 'SEM'); tile(x + cell + gp, Y1, cr(phase_img(z)), 'predicted phase')
            tile(x + 2 * (cell + gp), Y1, cr(mf.el_dark(z['eds'][el], ek, np.ones_like(z['drop_true']))), f'EDS {ek}')
            gp_px = (cr(z['gphase']) == (0 if letter == 'a' else 1)); e = cr(z['eds'][el].astype(np.float32)); dm = cr(z['drop_true']) > 0
            NUMS[letter] = dict(sample=s, enrich_in_phase=round(float(e[gp_px].mean() / max(e[dm].mean(), 1e-6)), 2), n_px=int(gp_px.sum()))
            x += 3 * cell + 2 * gp + 0.16
        fig.legend(handles=[Patch(color=mf.PH_COL[k], label=mf.PH[k]) for k in range(3)], loc='center left', bbox_to_anchor=(fx(x - 0.08), fy(Y1 + cell / 2)),
                   ncol=1, frameon=False, fontsize=6, handlelength=1.0, title='predicted\nphase', title_fontsize=6)
        # ---- row 2: (c) seeds vs hot spots, (d) recall by hot-spot size, (e) attention
        s, y0, x0, _ = Cc; z = exs[s]; ref, hit, cen = seed_match(z); W = 64; cr = lambda im: im[y0:y0 + W, x0:x0 + W]
        g = grey(z); U = 8; ov = cv2.resize((cr(g) * 255).astype(np.uint8), (W * U, W * U), interpolation=cv2.INTER_CUBIC)
        rc_ = cr(ref)
        for k in np.unique(rc_)[1:]:
            m = cv2.resize((rc_ == k).astype(np.uint8), (W * U, W * U), interpolation=cv2.INTER_NEAREST); cnt, _ = cv2.findContours(m, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
            cv2.drawContours(ov, cnt, -1, (30, 200, 80) if k in hit else (235, 30, 30), 3)
        for cy, cx in cen:
            if y0 <= cy < y0 + W and x0 <= cx < x0 + W: cv2.circle(ov, (int((cx - x0 + 0.5) * U), int((cy - y0 + 0.5) * U)), 6, (255, 210, 0), -1)
        group_title(xa, Y2, 'Seeds vs. EDS hot spots', 'c')
        tile(xa, Y2, cr(g), 'SEM'); tile(xa + cell + gp, Y2, ov / 255.0, 'seeds (yellow); hot spots\nhit (green) / missed (red)')
        rc = cr(ref); ids = np.unique(rc)[1:]; szs = np.bincount(ref.ravel())
        NUMS['c'] = dict(sample=s, n_ref=int(len(ids)), n_hit=int(sum(k in hit for k in ids)))
        allk = np.unique(ref)[1:]; NUMS['c'].update(droplet_recall=round(len(hit) / max(len(allk), 1), 3))
        # (d) recall as a function of hot-spot size over all example droplets
        szh, hh = [], []
        for z_ in exs.values():
            r_, h_, _ = seed_match(z_); s_ = np.bincount(r_.ravel())
            for k in np.unique(r_)[1:]: szh.append(s_[k]); hh.append(k in h_)
        szh, hh = np.array(szh), np.array(hh, float); bins = [(3, 5, '3–4'), (5, 10, '5–9'), (10, 20, '10–19'), (20, 50, '20–49'), (50, 10 ** 9, '≥50')]
        rec = [hh[(szh >= lo) & (szh < hi)].mean() for lo, hi, _ in bins]; nb = [int(((szh >= lo) & (szh < hi)).sum()) for lo, hi, _ in bins]
        a = plot_ax(2.58, Y2 + 0.12, 1.25, cell - 0.16, 'd', 'Seed recall by hot-spot size')
        a.bar(range(5), rec, 0.7, color=[LEVEL_CM(0.15 + 0.17 * i) for i in range(5)])
        for i, (r_, n_) in enumerate(zip(rec, nb)): a.text(i, r_ + 0.03, f'{r_:.0%}\nn={n_}', ha='center', va='bottom', fontsize=4.6, linespacing=1.0)
        a.set_xticks(range(5)); a.set_xticklabels([b[2] for b in bins], fontsize=5.2); a.set_xlabel('hot-spot size (EDS px)', labelpad=1)
        a.set_ylim(0, 1.3); a.set_yticks([0, 0.5, 1]); a.set_yticklabels(['0', '50%', '100%']); a.set_ylabel('recall', labelpad=1)
        NUMS['d'] = dict(recall=np.round(rec, 3).tolist(), n=nb, recall_all=round(float(hh.mean()), 3), recall_ge10=round(float(hh[szh >= 10].mean()), 3),
                         med_hit=float(np.median(szh[hh > 0])), med_missed=float(np.median(szh[hh == 0])), missed_le5=round(float((szh[hh == 0] <= 5).mean()), 3), n_ex=len(exs))
        # (e) attention over regions, whole droplet + strongest window
        W = 96; z = exs[Dd]; att = np.sqrt(z['att'] / max(z['att'].max(), 1e-9)); gl = z['grown']; g = grey(z)
        am = np.zeros(gl.shape, np.float32); m = gl > 0; am[m] = att[gl[m] - 1]
        col = matplotlib.colormaps.get_cmap('plasma')(0.12 + 0.88 * am)[..., :3]; ov = 0.25 + 0.55 * g; ov[m] = col[m]
        by0, by1, bx0, bx1 = square_box(z['drop_true'], 0.53)
        y0, x0, _ = best_window(am, W)
        ov_box = (ov * 255).astype(np.uint8).copy(); cv2.rectangle(ov_box, (x0, y0), (x0 + W, y0 + W), (255, 255, 255), 2)
        xe = 4.3; group_title(xe, Y2, 'Where the head looks', 'e')
        tile(xe, Y2, ov_box[by0:by1, bx0:bx1] / 255.0, 'attention (whole droplet)'); tile(xe + cell + gp, Y2, ov[y0:y0 + W, x0:x0 + W], 'attention (box)')
        cax = fig.add_axes([fx(xe + 2 * cell + gp + 0.05), fy(Y2), fx(0.06), fy(cell)])
        cb = fig.colorbar(matplotlib.cm.ScalarMappable(cmap=matplotlib.colors.LinearSegmentedColormap.from_list('pl', matplotlib.colormaps.get_cmap('plasma')(np.linspace(0.12, 1, 64)))), cax=cax)
        cb.set_ticks([0, 1]); cb.set_ticklabels(['0', 'max']); cb.set_label('√ attention', fontsize=5.5, labelpad=-4); cb.ax.tick_params(labelsize=5.5, length=1.5); cb.outline.set_linewidth(0.4)
        rr = z['rmap'].astype(np.float32); NUMS['e'] = dict(sample=Dd, att_share_rim=round(float(sum(z['att'][k - 1] for k in np.unique(gl[(gl > 0) & (rr > 0.8)]))), 3))
        # ---- rows 3 and 4: all 625 out-of-fold droplets
        hb, wb = 1.05, 1.22; xs = [0.42, 2.2, 3.98, 5.72]; yb3, yb4 = 2.1, 0.36
        mg, na, ca = Tg[:, 6], Tg[:, 0], Tg[:, 1]; rb = (np.arange(10) + 0.5) / 10
        def profile(a, k, lev, lo, hi, salt):
            for l, c in [(lo, LEVEL_CM(0.15)), (hi, LEVEL_CM(0.8))]:
                m = lev == l; a.plot(rb, pt[m, k].mean(0), color=c, lw=1.1, ls='--'); a.plot(rb, pp[m, k].mean(0), color=c, lw=1.1, label=f'{salt} {l:g} mM')
            a.set_xlabel('radial position r (centre → rim)', labelpad=1); a.set_ylabel(f'{EL[k]} signal (a.u.)', labelpad=1); a.set_xlim(0, 1)
            h0 = [Line2D([], [], color='#555555', ls='--', lw=1, label='EDS'), Line2D([], [], color='#555555', lw=1, label='predicted')]
            a.legend(handles=h0 + a.get_legend_handles_labels()[0], fontsize=4.8, frameon=False, loc='upper left', handlelength=1.5, labelspacing=0.2)
        # (f) S profile at the lowest and highest MgSO4 level
        a = plot_ax(xs[0], yb3, wb, hb, 'f', 'S profile vs. MgSO$_4$'); profile(a, 6, mg, 0.25, 2.0, 'MgSO$_4$')
        # (g) gain of the interior S signal and of the prediction over the MgSO4 range
        a = plot_ax(xs[1], yb3, wb, hb, 'g', 'Gain over the MgSO$_4$ range'); L = np.unique(mg)
        e = np.array([pt[mg == l, 6, :6].mean() for l in L]); p = np.array([pp[mg == l, 6, :6].mean() for l in L]); c = np.array([I['conc'][mg == l, 6].mean() for l in L])
        a.plot(L, L / L[0], color='#BBBBBB', lw=0.8, ls=':', marker='o', ms=2, label='true concentration')
        a.plot(L, e / e[0], color=C_EDS, lw=1.1, ls='--', marker='o', ms=2.5, label='EDS S, r<0.6')
        a.plot(L, p / p[0], color=C_OURS, lw=1.1, marker='o', ms=2.5, label='predicted S, r<0.6')
        a.plot(L, c / c[0], color=C_SALT[2], lw=1.1, marker='s', ms=2.5, label='predicted MgSO$_4$')
        a.set_yscale('log', base=2); a.set_yticks([1, 2, 4, 8]); a.set_yticklabels(['1×', '2×', '4×', '8×']); a.set_xscale('log', base=2); a.set_xticks(L); a.set_xticklabels([f'{v:g}' for v in L], fontsize=5.4); a.minorticks_off()
        a.set_xlabel('MgSO$_4$ (mM)', labelpad=1); a.set_ylabel('relative to 0.25 mM', labelpad=1); a.legend(fontsize=4.8, frameon=False, loc='upper left', handlelength=1.5, labelspacing=0.2)
        NUMS['g'] = dict(eds=np.round(e / e[0], 2).tolist(), pred_map=np.round(p / p[0], 2).tolist(), pred_conc=np.round(c / c[0], 2).tolist(), pred_over_true_at_2=round(float(c[-1] / 2), 2))
        # (h) Ca profile at the lowest and highest CaCl2 level: the interior does not change, the calcium goes to the rim crystals
        a = plot_ax(xs[2], yb3, wb, hb, 'h', 'Ca profile vs. CaCl$_2$'); profile(a, 1, ca, 0.5, 2.0, 'CaCl$_2$')
        Lc = np.unique(ca); ein = np.array([pt[ca == l, 1, :6].mean() for l in Lc])
        NUMS['h'] = dict(eds_inner_gain=np.round(ein / ein[0], 2).tolist(), eds_rim=[round(float(pt[ca == l, 1, 9].mean()), 4) for l in (0.5, 2.0)],
                         pred_rim=[round(float(pp[ca == l, 1, 9].mean()), 4) for l in (0.5, 2.0)])
        # (i) radial position of each predicted phase, per droplet
        a = plot_ax(xs[3], yb3, wb, hb, 'i', 'Where each phase forms'); pr_ = I['phase_r']
        bp = a.boxplot([pr_[:, k] for k in range(3)], widths=0.55, patch_artist=True, showfliers=False, medianprops=dict(color='black', lw=0.8),
                       whiskerprops=dict(lw=0.6), capprops=dict(lw=0.6), boxprops=dict(lw=0.6))
        for b_, k in zip(bp['boxes'], range(3)): b_.set_facecolor(mf.PH_COL[k])
        a.set_xticks([1, 2, 3]); a.set_xticklabels(mf.PH, fontsize=5.6); a.set_ylabel('mean radial position r', labelpad=1); a.set_ylim(0.3, 1.05)
        a.axhspan(0.85, 1.05, color='#EEEEEE', zorder=0); a.text(3.45, 1.0, 'rim', fontsize=5, color='#777777', ha='right', va='top')
        NUMS['i'] = dict(median=np.round(np.median(pr_, 0), 3).tolist(), q25=np.round(np.percentile(pr_, 25, 0), 3).tolist(), q75=np.round(np.percentile(pr_, 75, 0), 3).tolist())
        # (j) predicted phase area per salt level
        a = plot_ax(xs[0], yb4, wb, hb, 'j', 'Predicted phase area'); pf = I['phase_frac'] * 100; NUMS['j'] = {}
        for lev, k, cc, ls, lab_ in [(ca, 0, C_SALT[1], '-', 'gypsum vs. CaCl$_2$'), (mg, 0, C_SALT[2], '-', 'gypsum vs. MgSO$_4$'), (na, 1, C_SALT[0], '--', 'halite vs. NaHCO$_3$')]:
            L = np.unique(lev); mu = np.array([pf[lev == l, k].mean() for l in L]); se = np.array([pf[lev == l, k].std() / np.sqrt((lev == l).sum()) for l in L])
            a.errorbar(L, mu, yerr=1.96 * se, color=cc, ls=ls, marker='o', ms=2.5, lw=1.1, capsize=1.5, elinewidth=0.7, label=lab_); NUMS['j'][lab_] = np.round(mu, 2).tolist()
        Lna = np.unique(na); NUMS['j']['gypsum vs NaHCO3'] = [round(float(pf[na == l, 0].mean()), 2) for l in Lna]
        a.set_xlabel('salt level (mM)', labelpad=1); a.set_ylabel('area (% of droplet)', labelpad=1); a.set_xticks([0.5, 1, 1.5, 2]); a.set_ylim(0, None)
        a.legend(fontsize=4.8, frameon=False, loc='upper left', handlelength=1.6, labelspacing=0.2)
        # (k) number of seeds per droplet per salt level
        a = plot_ax(xs[1], yb4, wb, hb, 'k', 'Crystals per droplet'); ns = I['n_seeds']; NUMS['k'] = {}
        for lev, cc, lab_ in [(na, C_SALT[0], 'NaHCO$_3$'), (ca, C_SALT[1], 'CaCl$_2$'), (mg, C_SALT[2], 'MgSO$_4$')]:
            L = np.unique(lev); mu = np.array([ns[lev == l].mean() for l in L]); se = np.array([ns[lev == l].std() / np.sqrt((lev == l).sum()) for l in L])
            a.errorbar(L, mu, yerr=1.96 * se, color=cc, marker='o', ms=2.5, lw=1.1, capsize=1.5, elinewidth=0.7, label=lab_); NUMS['k'][lab_] = np.round(mu, 1).tolist()
        a.set_xlabel('salt level (mM)', labelpad=1); a.set_ylabel('seeds per droplet', labelpad=1); a.set_xticks([0.5, 1, 1.5, 2]); a.set_ylim(0, None)
        a.legend(fontsize=4.8, frameon=False, loc='lower right', handlelength=1.6, labelspacing=0.2)
        # (l) attention share on gypsum vs. CaCl2 and MgSO4 level
        a = plot_ax(xs[2], yb4, wb, hb, 'l', 'Attention follows CaCl$_2$, not MgSO$_4$'); ap = I['att_phase']; ok = ~np.isnan(ap).any(1)
        for k, (lev, lab_, cc) in enumerate([(ca, 'CaCl$_2$', C_SALT[1]), (mg, 'MgSO$_4$', C_SALT[2])]):
            L = np.unique(lev); mu = [ap[ok & (lev == l), 0].mean() for l in L]; se = [ap[ok & (lev == l), 0].std() / np.sqrt((ok & (lev == l)).sum()) for l in L]
            a.errorbar(L, mu, yerr=np.array(se) * 1.96, color=cc, marker='o', ms=2.5, lw=1.1, capsize=1.5, elinewidth=0.7, label=lab_)
            NUMS[f'l_{lab_}'] = np.round(mu, 3).tolist()
        a.set_xlabel('salt level (mM)', labelpad=1); a.set_ylabel('attention on gypsum', labelpad=1); a.set_ylim(0, 1); a.set_xticks([0.5, 1, 1.5, 2])
        a.legend(fontsize=4.8, frameon=False, loc='lower right')
        # (m) in-droplet Na signal per NaHCO3 level and detector mode
        a = plot_ax(xs[3], yb4, wb, hb, 'm', 'Na signal depends on the session'); L = np.unique(na); NUMS['m'] = {}
        for md, mk, dx in [('BEC', 'o', -0.06), ('SEI', 's', 0.06)]:
            xe_, ye, yp = [], [], []
            for i, l in enumerate(L):
                m = (na == l) & (mode == md)
                if m.sum() < 10: continue
                xe_.append(i + dx); ye.append(pt[m, 4].mean()); yp.append(pp[m, 4].mean()); NUMS['m'][f'{md}_{l:g}'] = [int(m.sum()), round(float(ye[-1]), 3), round(float(yp[-1]), 3)]
            a.plot(xe_, ye, mk, color=C_EDS, mfc='white' if md == 'SEI' else C_EDS, ms=3.2, mew=0.8, label=f'EDS, {md}')
            a.plot(xe_, yp, mk, color=C_OURS, mfc='white' if md == 'SEI' else C_OURS, ms=3.2, mew=0.8, label=f'predicted, {md}')
        a.set_xticks(range(len(L))); a.set_xticklabels([f'{v:g}' for v in L], fontsize=5.4); a.set_xlabel('NaHCO$_3$ (mM)', labelpad=1); a.set_ylabel('Na signal in droplet (a.u.)', labelpad=1)
        a.legend(fontsize=4.7, frameon=False, loc='lower right', ncol=1, handletextpad=0.2, labelspacing=0.15); a.set_ylim(0.035, 0.1)
        save(fig, out, 'fig_zoom')
    print('fig_zoom', json.dumps(NUMS))


def main():
    ap = argparse.ArgumentParser(); ap.add_argument('--only', nargs='*'); ap.add_argument('--out')
    a = ap.parse_args(); out = Path(a.out or ROOT / 'manuscript/e2e/figures'); out.mkdir(parents=True, exist_ok=True)
    for name, fn in dict(data=fig_data, intro=fig_intro, zoom=fig_zoom).items():
        if a.only and name not in a.only: continue
        fn(out)


if __name__ == '__main__':
    main()
