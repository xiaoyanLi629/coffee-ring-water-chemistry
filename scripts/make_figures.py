#!/usr/bin/env python
"""Paper / report figures from the finished experiments. Each figure is skipped (with a message) when its inputs are missing.

Inputs: results/analysis/{e2e_analysis.json, compare.json, infer_e2e_v10.npz, examples/*.npz}, results/cv5/ablation_pooled.json,
        results/cv5/<run>/fold*/pred_test.npz
Outputs: manuscript/e2e/figures/<name>.{pdf,png}
"""
import json
import traceback
from pathlib import Path

import cv2
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib import cm
from scipy import ndimage as ndi
from scipy.stats import spearmanr, pearsonr

ROOT = Path(__file__).resolve().parents[1]
AN = ROOT / 'results/analysis'; OUT = ROOT / 'manuscript/e2e/figures'; OUT.mkdir(parents=True, exist_ok=True)
EL = ['C', 'Ca', 'Cl', 'Mg', 'Na', 'O', 'S']; SALTS = ['NaHCO$_3$', 'CaCl$_2$', 'MgSO$_4$']; SK = ['NaHCO3', 'CaCl2', 'MgSO4']
LEVELS = [[0.25, 0.5, 0.75, 1.0, 2.0], [0.5, 0.75, 1.0, 1.5, 2.0], [0.25, 0.5, 0.75, 1.0, 2.0]]
EL_CMAP = {'C': 'Greys', 'Ca': 'Reds', 'Cl': 'Greens', 'Mg': 'Purples', 'Na': 'Oranges', 'O': 'Blues', 'S': 'YlOrBr'}
PH = ['gypsum', 'halite', 'other']; PH_COL = np.array([[0.90, 0.25, 0.20], [0.20, 0.55, 0.90], [0.95, 0.80, 0.15]])
TEAL, GREY, AMBER, RED = '#0e7c74', '#9aa5ab', '#b77a2b', '#a83a3a'
plt.rcParams.update({'font.family': 'DejaVu Sans', 'font.size': 9, 'axes.spines.top': False, 'axes.spines.right': False, 'savefig.dpi': 200})
ENS = ['e2e_v10', 'e2e_v10_s1', 'e2e_v10_s2', 'e2e_v10tv', 'e2e_v10tv_s1', 'e2e_v10tv_s2', 'e2e_v10tv_s3']


def save(fig, name):
    fig.savefig(OUT / f'{name}.pdf', bbox_inches='tight'); fig.savefig(OUT / f'{name}.png', bbox_inches='tight'); plt.close(fig); print('wrote', name)


def to_salts(y):
    y = np.atleast_2d(y); return np.stack([(y[:, 0] + y[:, 4]) / 2, (y[:, 1] + (y[:, 2] - 0.5) / 2) / 2, (y[:, 6] + y[:, 3] - 0.25) / 2], 1)


def ens_pooled():
    P, Y = [], []
    for f in range(5):
        L = [np.load(ROOT / 'results/cv5' / r / f'fold{f}' / 'pred_test.npz') for r in ENS]
        o = [np.argsort(z['sample_ids']) for z in L]
        P.append(np.mean([z['pred'][oo] for z, oo in zip(L, o)], 0)); Y.append(L[0]['target'][o[0]])
    return np.concatenate(P), np.concatenate(Y)


def el_rgb(x, el, mask, s=2.0):
    x = cv2.GaussianBlur(np.asarray(x, np.float32), (0, 0), s)
    hi = np.percentile(x[mask > 0], 99.5) if (mask > 0).any() else x.max()
    rgb = matplotlib.colormaps.get_cmap(EL_CMAP[el])(np.clip(x / max(hi, 1e-6), 0, 1))[..., :3]
    return np.where(mask[..., None] > 0, rgb, 1.0)


EL_DARK = {'C': '#E6E6E6', 'Ca': '#FF4D6D', 'Cl': '#3DDC84', 'Mg': '#B388FF', 'Na': '#4DA3FF', 'O': '#FF9F40', 'S': '#FFE14D'}


def el_dark(x, el, mask, s=2.0):
    """element map on black (EDS convention), stretched between the 2nd and 99.5th percentile inside the droplet so that pale and
    saturated maps both use the full range; off-droplet pixels are black"""
    x = cv2.GaussianBlur(np.asarray(x, np.float32), (0, 0), s); v = x[mask > 0] if (mask > 0).any() else x.ravel()
    lo, hi = np.percentile(v, 2), np.percentile(v, 99.5)
    u = np.clip((x - lo) / max(hi - lo, 1e-6), 0, 1) ** 0.9 * (mask > 0)
    return u[..., None] * np.array(matplotlib.colors.to_rgb(EL_DARK[el]))


def sem_stretch(sem, lo=0.5, hi=99.9, out=(0.08, 0.82)):
    """SEM grey levels mapped from two percentiles to a mid-grey range: the raw images differ in brightness between sessions, and a
    darker, less saturated background keeps the coloured overlays readable"""
    a, b = np.percentile(sem, [lo, hi]); u = np.clip((sem.astype(np.float32) - a) / max(b - a, 1e-6), 0, 1)
    return out[0] + (out[1] - out[0]) * u


def ex_layers(z):
    sem = z['sem'].astype(np.float32); g = np.repeat(sem[..., None], 3, -1); dp = (z['dp'].astype(np.float32) > 0.5).astype(np.uint8)
    drop = g * 0.6 + 0.4 * np.where(dp[..., None] > 0, np.array([0.15, 0.6, 0.55]), 0.0)
    dt = z['drop_true'].astype(np.uint8)
    cnt, _ = cv2.findContours(dt, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE); u = (drop * 255).astype(np.uint8).copy(); cv2.drawContours(u, cnt, -1, (255, 255, 255), 2)
    drop = u / 255.0
    inst = z['inst']; ids = np.unique(inst); ids = ids[ids > 0]
    seeds = (g * 255).astype(np.uint8).copy()
    for y, x in (ndi.center_of_mass(np.ones_like(inst), inst, ids) if len(ids) else []):
        cv2.circle(seeds, (int(x), int(y)), 1, (255, 200, 0), -1)
    sal = z['salt'].astype(np.float32); seeds = seeds / 255.0
    grown = z['grown']; rng = np.random.default_rng(1); col = rng.uniform(0.3, 1, (grown.max() + 1, 3))
    reg = g.copy(); m = grown > 0; reg[m] = 0.3 * g[m] + 0.7 * col[grown[m]]
    gph = z['gphase']; phase = g.copy(); m = gph >= 0; phase[m] = 0.25 * g[m] + 0.75 * PH_COL[gph[m]]
    return dict(sem=g, drop=drop, seeds=seeds, salt=np.where(dt[..., None] > 0, matplotlib.colormaps.get_cmap('magma')(np.clip(sal, 0, 1))[..., :3], 1.0),
                regions=reg, phase=phase, dp=dp, dt=dt, n_seeds=len(ids))


def fig_gallery():
    exs = sorted(AN.glob('examples/*.npz'))
    # per kind, the roundest example (circularity x aspect ratio from droplet_shape.json): showcase droplets must be round
    shape = json.loads((AN / 'droplet_shape.json').read_text()); rnd = lambda p: shape[p.stem]['circ'] * shape[p.stem]['aspect']
    pick = {}
    for p in exs:
        k = str(np.load(p)['kind'])
        if shape[p.stem]['round'] and (k not in pick or rnd(p) > rnd(pick[k])): pick[k] = p
    rows = [pick[k] for k in ['good', 'typical', 'poor'] if k in pick]
    if not rows: return print('skip gallery: no examples')
    cols = ['SEM', 'Step 1\ndroplet', 'Step 2\nCa predicted', 'Ca\nEDS', 'Step 2\nS predicted', 'S\nEDS',
            'Step 3a\nseeds', 'Salt hot spots\nEDS', 'Step 3b\nregions', 'Step 3c\nphase']
    rc = {'font.family': 'sans-serif', 'font.sans-serif': ['Arial', 'Helvetica', 'Liberation Sans', 'DejaVu Sans'], 'font.size': 6.5,
          'axes.linewidth': 0.6, 'xtick.major.width': 0.6, 'ytick.major.width': 0.6, 'xtick.major.size': 2, 'ytick.major.size': 2,
          'xtick.labelsize': 6, 'ytick.labelsize': 6, 'pdf.fonttype': 42, 'axes.unicode_minus': True, 'mathtext.default': 'regular'}
    nr, nc = len(rows), len(cols)
    # page width 180 mm; image cells are square, the bar column sits in its own grid so its y-axis gets room
    W_in, cell, gap = 180 / 25.4, 0.52, 0.03
    left, top_pad, bot_pad = 0.30, 0.30, 0.34
    H_in = top_pad + nr * cell + (nr - 1) * gap + bot_pad
    with plt.rc_context(rc):
        fig = plt.figure(figsize=(W_in, H_in))
        img_w = nc * cell + (nc - 1) * gap
        g1 = fig.add_gridspec(nr, nc, left=left / W_in, right=(left + img_w) / W_in, top=1 - top_pad / H_in, bottom=bot_pad / H_in,
                              wspace=gap / cell, hspace=gap / cell)
        g2 = fig.add_gridspec(nr, 1, left=(left + img_w + 0.34) / W_in, right=1 - 0.02 / W_in, top=1 - top_pad / H_in, bottom=bot_pad / H_in,
                              hspace=gap / cell * 2.5)
        for r, p in enumerate(rows):
            z = dict(np.load(p)); z['sem'] = sem_stretch(z['sem']); L = ex_layers(z)
            # steps 3a-3c are shown on a 112 px crop (crystals are a few px wide), centred where grown crystal area is densest
            Wc = 112; dens = ndi.uniform_filter((z['grown'] > 0).astype(np.float32), Wc); dens[:Wc // 2] = dens[-Wc // 2:] = 0; dens[:, :Wc // 2] = dens[:, -Wc // 2:] = 0
            cy, cx = np.unravel_index(dens.argmax(), dens.shape); y0, x0 = cy - Wc // 2, cx - Wc // 2
            crop = lambda im: im[y0:y0 + Wc, x0:x0 + Wc]
            sem_box = (L['sem'] * 255).astype(np.uint8).copy(); cv2.rectangle(sem_box, (x0, y0), (x0 + Wc, y0 + Wc), (255, 200, 0), 3)
            # whole-droplet columns are cropped to the same square around the droplet (true and predicted outline), 5% margin
            m = (L['dp'] > 0) | (L['dt'] > 0); ys, xs = np.nonzero(m); H0, W0 = m.shape
            c_y, c_x = (ys.min() + ys.max()) / 2, (xs.min() + xs.max()) / 2; half = 0.55 * max(np.ptp(ys), np.ptp(xs)) + 4
            by0, bx0 = int(max(0, c_y - half)), int(max(0, c_x - half)); by1, bx1 = int(min(H0, c_y + half)), int(min(W0, c_x + half))
            full = lambda im: im[by0:by1, bx0:bx1]
            ims = [full(sem_box / 255.0), full(L['drop']), full(el_dark(z['maps'][1], 'Ca', L['dp'])), full(el_dark(z['eds'][1], 'Ca', L['dt'])),
                   full(el_dark(z['maps'][6], 'S', L['dp'])), full(el_dark(z['eds'][6], 'S', L['dt'])),
                   crop(L['seeds']), crop(np.clip(z['salt'].astype(np.float32), 0, 1)[..., None] * (L['dt'][..., None] > 0) * np.array([1.0, 0.25, 0.75])), crop(L['regions']), crop(L['phase'])]
            for c, im in enumerate(ims):
                a = fig.add_subplot(g1[r, c]); a.imshow(np.clip(im, 0, 1), interpolation='lanczos'); a.set_xticks([]); a.set_yticks([])
                for sp in a.spines.values(): sp.set_visible(c >= 6); sp.set_linewidth(0.5); sp.set_color('#B58900')   # zoom panels framed like the box on the SEM
                if r == 0: a.set_title(cols[c], fontsize=6.3, pad=3, linespacing=1.0)
                if c == 0: a.set_ylabel(f"{str(z['kind'])}\n{p.stem.replace('_rep', '').replace('_', ' ')}", fontsize=6.3, labelpad=3, linespacing=1.35)
            a = fig.add_subplot(g2[r]); x = np.arange(3); t, pr = to_salts(z['target'])[0], to_salts(z['conc_ens'])[0]
            a.bar(x - 0.19, t, 0.36, color=GREY, label='true'); a.bar(x + 0.19, pr, 0.36, color=TEAL, label='predicted')
            a.set_xticks(x); a.set_xticklabels(SALTS if r == nr - 1 else [], fontsize=5.4); a.set_ylim(0, 2.3); a.set_yticks([0, 1, 2])
            a.set_ylabel('mM', fontsize=6, labelpad=1); a.tick_params(axis='x', length=0)
            a.grid(axis='y', color='#E3E3E3', lw=0.5); a.set_axisbelow(True)
            if r == 0: a.set_title('Step 4\nconcentration', fontsize=6.3, pad=3, linespacing=1.0)
        # one legend strip under the figure: bars and phase colours
        from matplotlib.patches import Patch
        hs = [Patch(color=GREY, label='true concentration'), Patch(color=TEAL, label='predicted concentration')] + [Patch(color=PH_COL[k], label=f'phase: {PH[k]}') for k in range(3)] + [Patch(color=(1.0, 0.25, 0.75), label='salt hot spot (EDS)')]
        lg = fig.legend(handles=hs, loc='lower center', bbox_to_anchor=(0.5, 0.0), ncol=6, frameon=False, fontsize=6, handlelength=1.1,
                        columnspacing=1.2, handletextpad=0.4, borderaxespad=0.15)
        fig.savefig(OUT / 'fig_gallery_steps.pdf'); fig.savefig(OUT / 'fig_gallery_steps.png', dpi=300); plt.close(fig); print('wrote fig_gallery_steps')


def main():
    for f in [fig_gallery]:   # Fig. 6 of the paper; the other figures are in make_figures_v2.py and make_figures_extra.py
        try:
            f()
        except Exception:
            print(f'FAILED {f.__name__}'); traceback.print_exc()


if __name__ == '__main__':
    main()
