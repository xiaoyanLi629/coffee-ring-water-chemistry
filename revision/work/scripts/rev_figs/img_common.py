#!/usr/bin/env python
"""Shared paths, data access and display helpers of the revised image figures (fig_data, fig_intro, fig_zoom,
fig_gallery_steps, fig_architecture_paper_v4).

The display helpers (el_dark, sem_stretch, EL_DARK, PH_COL, RC) are copies of scripts/make_figures.py and
scripts/make_figures_extra.py of the first submission, so that the style stays the same. Nothing is written outside
revision/manuscript_rev/figures/; existing result and cache folders are only read.
"""
import os
import sys

sys.dont_write_bytecode = True
os.environ['CUDA_VISIBLE_DEVICES'] = ''
os.environ['COFFEE_PRECACHE'] = '/nonexistent/x'
os.environ.setdefault('NO_ALBUMENTATIONS_UPDATE', '1')
os.environ.setdefault('HF_HUB_OFFLINE', '1')

import csv
import json
from pathlib import Path

import cv2
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from scipy import ndimage as ndi

cv2.setNumThreads(4)

ROOT = Path(os.environ.get('COFFEE_ROOT') or Path(__file__).resolve().parents[4])
REV = ROOT / 'revision'
WORK = REV / 'work'
CV = WORK / 'results/cv5'
IV = WORK / 'results/rev_extra'                       # iv_run.py outputs (identity.npz batch 1, maps224.npz = 8-fold averaged maps)
B8 = IV / 'crystal_main_b8'                           # identity outputs at the batch size of the training evaluation
EV = WORK / 'results/rev_eval'
EX = WORK / 'results/rev_eval_extra'
TGT = REV / 'droplet_mask/e2e_targets_v2'             # training targets of the revision (corrected droplet masks)
OLD_AN = ROOT / 'results/analysis'                    # first submission (read only)
SAMPLES = Path(os.environ.get('COFFEE_DATASET_ROOT') or Path(os.environ.get('COFFEE_ROOT') or Path(__file__).resolve().parents[4]).parent / 'CoffeeRing_Crystallization_Dataset') / 'metadata/samples.csv'
OUT = REV / 'manuscript_rev/figures'
DATA = OUT / 'img_data'

EL = ['C', 'Ca', 'Cl', 'Mg', 'Na', 'O', 'S']
SALTS = ['NaHCO$_3$', 'CaCl$_2$', 'MgSO$_4$']
SK = ['NaHCO3', 'CaCl2', 'MgSO4']
LEVELS = [[0.25, 0.5, 0.75, 1.0, 2.0], [0.5, 0.75, 1.0, 1.5, 2.0], [0.25, 0.5, 0.75, 1.0, 2.0]]
MGCL2 = 0.25
PH = ['gypsum', 'halite', 'other']
PH_COL = np.array([[0.90, 0.25, 0.20], [0.20, 0.55, 0.90], [0.95, 0.80, 0.15]])
TEAL, GREY = '#0e7c74', '#9aa5ab'
EL_DARK = {'C': '#E6E6E6', 'Ca': '#FF4D6D', 'Cl': '#3DDC84', 'Mg': '#B388FF', 'Na': '#4DA3FF', 'O': '#FF9F40', 'S': '#FFE14D'}
C_OURS, C_BASE, C_EDS, C_TRAIN = '#0077BB', '#9A9A9A', '#555555', '#D9822B'
C_SALT = ['#3B6FB6', '#228833', '#EE6677']
MM = 1 / 25.4
RC = {'font.family': 'sans-serif', 'font.sans-serif': ['Arial', 'Helvetica', 'Liberation Sans', 'DejaVu Sans'], 'font.size': 6.5,
      'axes.linewidth': 0.6, 'xtick.major.width': 0.6, 'ytick.major.width': 0.6, 'xtick.major.size': 2, 'ytick.major.size': 2,
      'xtick.labelsize': 6, 'ytick.labelsize': 6, 'pdf.fonttype': 42, 'axes.unicode_minus': True, 'mathtext.default': 'regular',
      'axes.spines.top': False, 'axes.spines.right': False}

ENSEMBLE = [f'main_recipe_s{i}' for i in range(3)] + [f'main_recipe_tv_s{i}' for i in range(4)]   # scripts/rev/eval_config.py
SINGLE = [f'main_recipe_s{i}' for i in range(5)]


# ------------------------------------------------------------------------------------------------------------ names and metadata
def tname(sid):
    t, s, rep = sid.split('_', 2)
    return f'Table_{t[1:]}__Sample_{s[1:]}__{rep}'


def sid_of(name):
    t, s, rep = name.split('__')
    return f"T{t.split('_')[1]}_S{s.split('_')[1]}_{rep}"


def key_of(sid):
    t, s, rep, _ = sid.split('_')
    return (int(t[1:]), int(s[1:]), int(rep))


def samples():
    rows = list(csv.DictReader(open(SAMPLES)))
    for r in rows:
        r['sid'] = f"T{r['table']}_S{r['sample']}_{r['replicate']}_rep"
        r['salts'] = tuple(float(r[k]) for k in ('NaHCO3_mM', 'CaCl2_mM', 'MgSO4_mM'))
    return rows


def targets(sid):
    """training targets of the revision on the 448 grid: droplet (uint8), EDS salt hot-spot map (0-1)."""
    z = np.load(TGT / f'{tname(sid)}.npz')
    return z['drop_hull'].astype(np.uint8), z['salt'].astype(np.float32) / 255.0


def split_folds():
    return json.loads((WORK / 'data/splits/cv5_seed2026.json').read_text())['folds']


def fold_of(sid):
    k = key_of(sid)[:2]
    for f, fo in enumerate(split_folds()):
        if list(k) in [list(x) for x in fo['test']]:
            return f
    raise KeyError(sid)


# ------------------------------------------------------------------------------------------------------------ predictions
def pred_fold(run, f):
    z = np.load(CV / run / f'fold{f}' / 'pred_test.npz')
    o = np.argsort(z['sample_ids'])
    return z['sample_ids'][o], z['pred'][o].astype(np.float64), z['target'][o].astype(np.float64)


def ensemble_fold(f, runs=ENSEMBLE):
    P = []
    for r in runs:
        ids, p, Y = pred_fold(r, f)
        P.append(p)
    return ids, np.mean(P, 0), Y


def to_salts(y):
    y = np.atleast_2d(np.asarray(y, np.float64))
    return np.stack([(y[:, 0] + y[:, 4]) / 2, (y[:, 1] + (y[:, 2] - 2 * MGCL2) / 2) / 2, (y[:, 6] + y[:, 3] - MGCL2) / 2], 1)


# ------------------------------------------------------------------------------------------------------------ droplet shape
def shape_of(mask):
    """same definition as scripts/droplet_shape.py (first submission), applied to any binary droplet mask."""
    m = (mask > 0).astype(np.uint8)
    cnt, _ = cv2.findContours(m, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
    c = max(cnt, key=cv2.contourArea); A, P = cv2.contourArea(c), cv2.arcLength(c, True)
    (w, h) = cv2.minAreaRect(c)[1]; circ = 4 * np.pi * A / max(P, 1) ** 2; ar = min(w, h) / max(max(w, h), 1)
    return dict(circ=round(float(circ), 3), aspect=round(float(ar), 3), area_frac=round(float(m.mean()), 3), round=bool(circ >= 0.85 and ar >= 0.92))


# ------------------------------------------------------------------------------------------------------------ display helpers
def off(ax):
    ax.set_xticks([]); ax.set_yticks([])
    for sp in ax.spines.values(): sp.set_visible(False)


def frame(ax, color, lw=0.6, ls='-'):
    for sp in ax.spines.values(): sp.set_visible(True); sp.set_color(color); sp.set_linewidth(lw); sp.set_linestyle(ls)


def panel(fig, x, y, letter):
    fig.text(x, y, f'({letter})', fontsize=8, fontweight='bold', ha='left', va='top')


def save(fig, name):
    OUT.mkdir(parents=True, exist_ok=True)
    fig.savefig(OUT / f'{name}.pdf', dpi=300); fig.savefig(OUT / f'{name}.png', dpi=300); plt.close(fig); print('wrote', name, flush=True)


def square_box(mask, pad=0.56):
    ys, xs = np.nonzero(mask); H, W = mask.shape
    cy, cx = (ys.min() + ys.max()) / 2, (xs.min() + xs.max()) / 2; half = pad * max(np.ptp(ys), np.ptp(xs)) + 4 * (H // 448)
    half = min(half, cy, cx, H - cy, W - cx)
    return int(cy - half), int(cy + half), int(cx - half), int(cx + half)


def el_dark(x, el, mask, s=2.0):
    """element map on black (EDS convention), stretched between the 2nd and 99.5th percentile inside the droplet;
    off-droplet pixels are black (copy of make_figures.el_dark)."""
    x = cv2.GaussianBlur(np.asarray(x, np.float32), (0, 0), s); v = x[mask > 0] if (mask > 0).any() else x.ravel()
    lo, hi = np.percentile(v, 2), np.percentile(v, 99.5)
    u = np.clip((x - lo) / max(hi - lo, 1e-6), 0, 1) ** 0.9 * (mask > 0)
    return u[..., None] * np.array(matplotlib.colors.to_rgb(EL_DARK[el]))


def eds_dark(x, el, s=2.0, ref_mask=None):
    """EDS map on black: smoothed, scaled to the 99.5th percentile inside ref_mask (copy of make_figures_extra.eds_dark)."""
    x = cv2.GaussianBlur(np.asarray(x, np.float32), (0, 0), s)
    hi = np.percentile(x[ref_mask > 0] if ref_mask is not None and (ref_mask > 0).any() else x, 99.5)
    v = np.clip(x / max(hi, 1e-6), 0, 1) ** 0.8
    return v[..., None] * np.array(matplotlib.colors.to_rgb(EL_DARK[el]))


def sem_stretch(sem, lo=0.5, hi=99.9, out=(0.08, 0.82)):
    """display only: grey levels of one image mapped from two of its percentiles to a mid-grey range (copy of make_figures.sem_stretch)."""
    a, b = np.percentile(sem, [lo, hi]); u = np.clip((sem.astype(np.float32) - a) / max(b - a, 1e-6), 0, 1)
    return out[0] + (out[1] - out[0]) * u


def to_size(mask, size):
    """nearest-neighbour resize of a (H,W) map to (size,size)."""
    return cv2.resize(mask, (size, size), interpolation=cv2.INTER_NEAREST)


# ------------------------------------------------------------------------------------------------------------ one droplet
def label_phase(argm, ids, pi):
    """grown-region label image (seed ids) -> per-pixel predicted phase (-1 = film), and the row of each crystal."""
    ids = ids.astype(np.int64); M = int(max(argm.max(), ids.max() if len(ids) else 0)) + 1
    ph = -np.ones(M, np.int64)
    if len(ids): ph[ids] = pi.argmax(1)
    return ph[argm]


def droplet(sid):
    """everything the figures show for one droplet, from img_data/droplets/<sid>.npz (img_infer.py)."""
    z = dict(np.load(DATA / 'droplets' / f'{sid}.npz'))
    z['sem'] = z['sem896'].astype(np.float32) / 255.0
    z['gphase'] = label_phase(z['argm'], z['ids'], z['pi'])
    return z


def crop_fn(y0, y1, x0, x1, base=896):
    """crop of a square window given in base-grid pixels, applied to an image of any grid size."""
    def f(im):
        s = im.shape[0] / base
        return im[int(round(y0 * s)):int(round(y1 * s)), int(round(x0 * s)):int(round(x1 * s))]
    return f


def layers(z, stretch=True):
    """step images of one droplet on the 896 grid (as make_figures.ex_layers, pixel sizes doubled)."""
    sem = z['sem']
    g1 = sem_stretch(sem) if stretch else sem
    g = np.repeat(g1[..., None], 3, -1).astype(np.float64)
    dp = z['droplet'].astype(np.uint8)                                   # predicted droplet (probability > 0.5)
    dt = to_size(z['drop448'], 896)                                      # training droplet mask
    drop = g * 0.6 + 0.4 * np.where(dp[..., None] > 0, np.array([0.15, 0.6, 0.55]), 0.0)
    cnt, _ = cv2.findContours(dt, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
    u = (drop * 255).astype(np.uint8).copy(); cv2.drawContours(u, cnt, -1, (255, 255, 255), 4)
    drop = u / 255.0
    seeds_lab = z['seeds'].astype(np.int32); ids = np.unique(seeds_lab); ids = ids[ids > 0]
    cen = np.array(ndi.center_of_mass(np.ones_like(seeds_lab), seeds_lab, ids)) if len(ids) else np.zeros((0, 2))
    seeds = (g * 255).astype(np.uint8).copy()
    for y, x in cen:
        cv2.circle(seeds, (int(round(x)), int(round(y))), 2, (255, 200, 0), -1)
    seeds = seeds / 255.0
    argm = z['argm'].astype(np.int64); rng = np.random.default_rng(1); col = rng.uniform(0.3, 1, (int(argm.max()) + 1, 3))
    reg = g.copy(); m = argm > 0; reg[m] = 0.3 * g[m] + 0.7 * col[argm[m]]
    gph = z['gphase']; phase = g.copy(); m = gph >= 0; phase[m] = 0.25 * g[m] + 0.75 * PH_COL[gph[m]]
    return dict(sem=g, drop=drop, seeds=seeds, regions=reg, phase=phase, dp=dp, dt=dt, cen=cen)
