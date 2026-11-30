#!/usr/bin/env python
"""Results figures, version 2 (multi-panel, publication layout).

Inputs (repo layout)   results/analysis/{compare.json, tables.json, e2e_analysis.json, infer_e2e_v10.npz},
                       results/cv5/ablation_pooled.json, results/cv5/<run>/fold{0..4}/{pred_test.npz, metrics.json[, metrics_eval.json]},
                       $COFFEE_DATASET_ROOT/metadata/samples.csv
Outputs                manuscript/e2e/figures/fig_{models,ablation,predictions,robustness,analysis,perfold,radar}.{pdf,png}
                       + figures_v2_numbers.json (every number annotated in the figures)

usage  python scripts/make_figures_v2.py                      # on the server, repo layout
       python scripts/make_figures_v2.py --local DIR --out O  # flat layout: DIR/{*.json,*.npz,samples.csv,cv5/<run>/fold*/...}

Protocols (as in compare_runs.py)
  fold   : R2 per element on the test fold, mean over 7 elements, mean over 5 folds  (headline, recipe-grouped CV)
  pooled : R2 over all held-out droplets of the 5 folds together               (session split: a held-out day has one NaHCO3 level)
Bootstrap CIs: recipes resampled with replacement within each test fold, 1000 draws, seed 0; the group score is the mean over seeds.
"""
import os
import argparse
import csv
import json
import re
from pathlib import Path

import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.colors import TwoSlopeNorm
from scipy.stats import spearmanr, pearsonr

# ----------------------------------------------------------------------------------------------------------------- constants
EL = ['C', 'Ca', 'Cl', 'Mg', 'Na', 'O', 'S']
SK = ['NaHCO3', 'CaCl2', 'MgSO4']; SALTS = ['NaHCO$_3$', 'CaCl$_2$', 'MgSO$_4$']
LEVELS = [[0.25, 0.5, 0.75, 1.0, 2.0], [0.5, 0.75, 1.0, 1.5, 2.0], [0.25, 0.5, 0.75, 1.0, 2.0]]
ENS = ['e2e_v10', 'e2e_v10_s1', 'e2e_v10_s2', 'e2e_v10tv', 'e2e_v10tv_s1', 'e2e_v10tv_s2', 'e2e_v10tv_s3']
MM = 1 / 25.4
B_BOOT, SEED = 1000, 0

# colour-blind-safe palette (Tol "vibrant" + navy for the ensemble, neutral grey for the staged pipeline)
C = dict(full='#0077BB', ens='#0B3C6E', staged='#6E6E6E', resnet50='#EE7733', convnext='#CC3311', effnet='#AA3377',
         vit='#33BBEE', swin='#009988', conconly='#8C8C8C', nocrystal='#B5B5B5', conconly_init='#332288', noinit='#EE3377')
C_SALT = ['#3B6FB6', '#228833', '#EE6677']
# the other baselines (keys from discover_baselines in fig_models and from table labels in fig_radar)
for _net, _lab, _col in [('resnet101', 'ResNet-101', '#661100'), ('densenet121', 'DenseNet-121', '#997700'), ('regnety_032', 'RegNetY-3.2GF', '#6699CC'),
                         ('efficientnet_b4', 'EfficientNet-B4', '#999933'), ('convnext_small', 'ConvNeXt-S', '#BB5566'),
                         ('vit_small_patch14_dinov2', 'DINOv2 ViT-S/14 (lr 3e-5)', '#DDAA33')]:
    C['b_' + _net] = C['b_' + _lab] = _col

C_PHASE = ['#882255', '#1F9E89', '#B8960C']; PH = ['gypsum', 'halite', 'other']
GREY, INK = '#9A9A9A', '#222222'

# model registry: key -> label, family, cv runs, session runs
MODELS = {
    'ens':       ('Full model, 7-run ensemble', 'ours', ENS, None),
    'full':      ('Full model (single)', 'ours', ['e2e_v10'] + [f'e2e_v10_s{s}' for s in range(1, 5)], [f'sess_v10_s{s}' for s in range(5)]),
    'staged':    ('Staged U-Net → regressor', 'staged', ['step3_unet_pc448_reg', 'step3_unet_pc448_reg_s1', 'step3_unet_pc448_reg_s2'], None),
    'convnext':  ('ConvNeXt-T (SEM only)', 'cnn', [f'base_convnext_tiny_s{s}' for s in range(3)], [f'base_sess_convnext_tiny_s{s}' for s in range(3)]),
    'effnet':    ('EfficientNetV2-S (SEM only)', 'cnn', [f'base_tf_efficientnetv2_s_s{s}' for s in range(3)], [f'base_sess_tf_efficientnetv2_s_s{s}' for s in range(3)]),
    'swin':      ('Swin-T (SEM only)', 'transformer', [f'base_swin_tiny_patch4_window7_224_s{s}' for s in range(3)], None),
    'vit':       ('ViT-S/16 (SEM only)', 'transformer', [f'base_lr3e5_vit_small_patch16_224_s{s}' for s in range(3)], None),   # ViTs: lr 3e-5
    'resnet50':  ('ResNet-50 (SEM only)', 'cnn', [f'base_resnet50_s{s}' for s in range(3)], [f'base_sess_resnet50_s{s}' for s in range(3)]),
    'conconly':  ('Ablation: step losses off, no EDS init', 'ablation', ['abl10_conconly'] + [f'abl10_conconly_s{s}' for s in range(1, 5)], [f'sess10_conconly_s{s}' for s in range(3)]),
    'nocrystal': ('Ablation: no crystal branch', 'ablation', ['abl10_nocrystal'] + [f'abl10_nocrystal_s{s}' for s in range(1, 5)], [f'sess10_nocrystal_s{s}' for s in range(3)]),
    'conconly_init': ('Ablation: step losses off, EDS init kept', 'ablation', ['abl10_conconly_init'] + [f'abl10_conconly_init_s{s}' for s in range(1, 3)], [f'sess10_conconly_init_s{s}' for s in range(5)]),
    'noinit':    ('Ablation: no EDS-pretrained init', 'ablation', ['abl10_noinit'] + [f'abl10_noinit_s{s}' for s in range(1, 3)], [f'sess10_noinit_s{s}' for s in range(3)]),
}
ABL = [('noinit', 'No EDS init'), ('conconly_init', 'No step losses'), ('conconly', 'No step losses, no init'),
       ('nomap_init', 'No map loss'), ('nomap', 'No map loss, no init'),
       ('nosem', 'No SEM branch'), ('nostats', 'No ring statistics'), ('noconcept', 'No concept CNN'),
       ('meanpool', 'Mean pooling'), ('nocrystal', 'No crystal branch'), ('fixeddisk', 'Fixed disks'),
       ('iters1', 'One growth round'), ('cellpose', 'Cellpose seeds'), ('noradial', 'No radial prior')]
RADAR_ABL = ['noinit', 'conconly_init', 'conconly', 'nomap', 'nocrystal', 'fixeddisk', 'cellpose']   # panel (c) of the radar figure

NUM = {}   # every number that is annotated in a figure


def note(fig, key, val):
    """Record (and print) a number that appears in a figure."""
    NUM.setdefault(fig, {})[key] = val
    print(f'[{fig}] {key}: {json.dumps(val) if not isinstance(val, str) else val}')


# ----------------------------------------------------------------------------------------------------------------- style
plt.rcParams.update({
    'font.family': 'sans-serif', 'font.sans-serif': ['Arial', 'Helvetica', 'Liberation Sans', 'DejaVu Sans'],
    'font.size': 7, 'axes.titlesize': 7.5, 'axes.labelsize': 7, 'xtick.labelsize': 6.5, 'ytick.labelsize': 6.5, 'legend.fontsize': 6.5,
    'axes.linewidth': 0.6, 'xtick.major.width': 0.6, 'ytick.major.width': 0.6, 'xtick.major.size': 2.2, 'ytick.major.size': 2.2,
    'xtick.major.pad': 2, 'ytick.major.pad': 2, 'axes.labelpad': 2.5,
    'axes.spines.top': False, 'axes.spines.right': False, 'axes.edgecolor': INK, 'xtick.color': INK, 'ytick.color': INK, 'text.color': INK,
    'lines.linewidth': 1.0, 'lines.markersize': 4, 'legend.frameon': False, 'legend.handlelength': 1.6, 'legend.handletextpad': 0.5,
    'legend.columnspacing': 1.2, 'legend.labelspacing': 0.3, 'pdf.fonttype': 42, 'ps.fonttype': 42, 'savefig.dpi': 300, 'figure.dpi': 100,
    'axes.unicode_minus': True, 'axes.titleweight': 'normal'})
_FONT = next((f for f in ['Arial', 'Helvetica', 'Liberation Sans', 'DejaVu Sans'] if f in {x.name for x in matplotlib.font_manager.fontManager.ttflist}), 'DejaVu Sans')
plt.rcParams.update({'mathtext.fontset': 'custom', 'mathtext.rm': _FONT, 'mathtext.it': f'{_FONT}:italic', 'mathtext.bf': f'{_FONT}:bold', 'mathtext.default': 'regular'})


def panel(ax, letter, x=None, y=None):
    """register a panel letter; it is placed in save() at the left edge of the axes' tight bbox (ylabel included), just above the axes"""
    ax.figure._panels = getattr(ax.figure, '_panels', []) + [(ax, letter)]


def layout(fig, bottom=0.0):
    """constrained layout inside a rect that leaves a strip for panel letters at the top and (optionally) a legend at the bottom"""
    top = 1 - (8 * 1.25 / 72) / fig.get_figheight() - 0.01   # one 8-pt line + padding, in figure fraction
    fig.get_layout_engine().set(rect=(0, bottom, 1, top - bottom))   # rect = (left, bottom, width, height)
    fig._layout_top = top


def place_panels(fig):
    if not hasattr(fig, '_layout_top'): layout(fig)
    fig.canvas.draw(); ren = fig.canvas.get_renderer()
    for ax, letter in getattr(fig, '_panels', []):
        tb = ax.get_tightbbox(ren).transformed(fig.transFigure.inverted()); pos = ax.get_position()
        fig.text(max(tb.x0, 0.002), min(pos.y1 + 0.012, fig._layout_top + 0.005), f'({letter})', fontsize=8, fontweight='bold', ha='left', va='bottom')


def shared_legend(fig, handles, labels, bottom=0.075, **kw):
    """figure-level legend in a reserved strip under the panels (kept out of the constrained-layout accounting)"""
    layout(fig, bottom)
    lg = fig.legend(handles, labels, loc='lower center', bbox_to_anchor=(0.5, 0.0), borderaxespad=0, **kw); lg.set_in_layout(False)
    return lg


def tidy(ax, grid='x'):
    ax.grid(axis=grid, color='#E3E3E3', lw=0.5, zorder=0); ax.set_axisbelow(True)


# ----------------------------------------------------------------------------------------------------------------- data
class Data:
    def __init__(self, an, cv5, meta, abl=None):
        self.an, self.cv5 = Path(an), Path(cv5); self._cache = {}; self.abl = Path(abl) if abl else self.cv5 / 'ablation_pooled.json'
        self.meta = {r['droplet_id']: r for r in csv.DictReader(open(meta))}

    def run(self, name):
        """-> [(P, Y, ids)] per fold, ids sorted; None if any fold is missing"""
        if name in self._cache: return self._cache[name]
        out = []
        for f in range(5):
            p = self.cv5 / name / f'fold{f}' / 'pred_test.npz'
            if not p.exists(): self._cache[name] = None; return None
            z = np.load(p); o = np.argsort(z['sample_ids']); P = z['pred_point'] if 'pred_point' in z else z['pred']
            out.append((P[o].astype(np.float64), z['target'][o].astype(np.float64), z['sample_ids'][o]))
        self._cache[name] = out; return out

    def group(self, runs):
        rs = [self.run(r) for r in runs]; rs = [r for r in rs if r]
        if rs and len(rs) > 1:
            for r in rs[1:]:
                assert all(np.array_equal(r[f][2], rs[0][f][2]) for f in range(5)), 'seed runs must share droplets per fold'
        return rs

    def ensemble(self, runs):
        rs = self.group(runs); assert len(rs) == len(runs), 'ensemble member missing'
        return [[(np.mean([r[f][0] for r in rs], 0), rs[0][f][1], rs[0][f][2]) for f in range(5)]]

    def cv(self, key):
        runs = MODELS[key][2]
        return self.ensemble(runs) if key == 'ens' else self.group(runs)

    def session(self, key):
        runs = MODELS[key][3]; return self.group(runs) if runs else []

    def info(self, sid):
        t, s, rep = sid.split('_')[:3]; return self.meta[f'{t}_{s}_R{rep}']

    def metrics(self, name):
        """per-fold metrics.json (+ metrics_eval.json overrides for region metrics), None if incomplete"""
        M = []
        for f in range(5):
            p = self.cv5 / name / f'fold{f}' / 'metrics.json'
            if not p.exists(): return None
            m = json.loads(p.read_text()); q = p.with_name('metrics_eval.json')
            if q.exists():
                e = json.loads(q.read_text())
                for k in ('region_iou', 'region_comp_r'):
                    if e.get(k): m[k] = e[k]
            M.append(m)
        return M


def to_salts(y):
    y = np.atleast_2d(y)
    return np.stack([(y[:, 0] + y[:, 4]) / 2, (y[:, 1] + (y[:, 2] - 0.5) / 2) / 2, (y[:, 6] + y[:, 3] - 0.25) / 2], 1)


def r2(p, y):
    den = ((y - y.mean(0)) ** 2).sum(0)
    with np.errstate(divide='ignore', invalid='ignore'):
        return np.where(den > 0, 1 - ((p - y) ** 2).sum(0) / den, np.nan)


def full_idx(run): return [np.arange(len(run[f][2])) for f in range(5)]


def fold_r2(run, idx=None, salts=False):
    """headline: per-fold R2 (7 elements, or 3 salts), mean over folds -> (7,) or (3,)"""
    idx = idx or full_idx(run); tf = to_salts if salts else (lambda x: x)
    return np.nanmean([r2(tf(run[f][0][idx[f]]), tf(run[f][1][idx[f]])) for f in range(5)], 0)


def pooled_r2(run, idx=None, salts=False):
    idx = idx or full_idx(run); tf = to_salts if salts else (lambda x: x)
    P = np.concatenate([run[f][0][idx[f]] for f in range(5)]); Y = np.concatenate([run[f][1][idx[f]] for f in range(5)])
    return r2(tf(P), tf(Y))


def per_fold(run, salts=False):
    """(5, 7) or (5, 3): R2 of each test fold"""
    tf = to_salts if salts else (lambda x: x)
    return np.array([r2(tf(run[f][0]), tf(run[f][1])) for f in range(5)])


def recipes(ids): return np.array(['_'.join(s.split('_')[:2]) for s in ids])


def boot_indices(ref, B=B_BOOT, seed=SEED):
    """recipe bootstrap: resample recipes with replacement within each test fold"""
    rng = np.random.default_rng(seed); recs = [recipes(ref[f][2]) for f in range(5)]
    ur = [np.unique(r) for r in recs]; mem = [{r: np.where(recs[f] == r)[0] for r in ur[f]} for f in range(5)]
    return [[np.concatenate([mem[f][r] for r in rng.choice(ur[f], len(ur[f]))]) for f in range(5)] for _ in range(B)]


def gscore(runs, fn, idx=None):
    """group score = mean over seed runs"""
    return np.mean([fn(r, idx) for r in runs], 0)


def boot_ci(runs, fn, IDX):
    """point estimate and 95 % percentile CI of the group score under the recipe bootstrap"""
    pt = gscore(runs, fn); bs = np.array([gscore(runs, fn, idx) for idx in IDX])
    return pt, np.nanpercentile(bs, 2.5, 0), np.nanpercentile(bs, 97.5, 0)


def fmt_ci(pt, lo, hi, d=3): return f'{pt:.{d}f} [{lo:.{d}f}, {hi:.{d}f}]'


def save(fig, out, name):
    place_panels(fig)
    fig.savefig(out / f'{name}.pdf'); fig.savefig(out / f'{name}.png', dpi=300); plt.close(fig); print('wrote', name)


def model_handle(key, **kw):
    mk = dict(ens='D', staged='s').get(key, 'o')
    kw = dict(dict(ms=4, lw=1.2), **kw)
    return Line2D([], [], color=C[key], marker=mk, **kw)


def spread_labels(y, gap, lo, hi):
    """push label positions apart (keeps order) so adjacent labels are >= gap apart"""
    y = np.array(y, float); order = np.argsort(y); out = y.copy()
    for _ in range(50):
        moved = False
        for a, b in zip(order[:-1], order[1:]):
            if out[b] - out[a] < gap:
                m = (out[a] + out[b]) / 2; out[a], out[b] = m - gap / 2, m + gap / 2; moved = True
        if not moved: break
    return np.clip(out, lo, hi)


# ----------------------------------------------------------------------------------------------------------------- figure 1
NET_LABELS = {'resnet50': 'ResNet-50', 'resnet101': 'ResNet-101', 'convnext_tiny': 'ConvNeXt-T', 'convnext_small': 'ConvNeXt-S', 'tf_efficientnetv2_s': 'EfficientNetV2-S',
              'efficientnet_b4': 'EfficientNet-B4', 'densenet121': 'DenseNet-121', 'regnety_032': 'RegNetY-3.2GF', 'vit_small_patch16_224': 'ViT-S/16',
              'vit_small_patch14_dinov2': 'ViT-S/14 (DINOv2)', 'swin_tiny_patch4_window7_224': 'Swin-T'}
KEY_OF_NET = {'resnet50': 'resnet50', 'convnext_tiny': 'convnext', 'tf_efficientnetv2_s': 'effnet', 'vit_small_patch16_224': 'vit', 'swin_tiny_patch4_window7_224': 'swin'}


def discover_baselines(D):
    """add every complete SEM-only baseline base_<net>_s* found under results/cv5 to MODELS (key b_<net> unless already registered)"""
    nets = sorted({re.sub(r'_s\d+$', '', p.name)[5:] for p in D.cv5.glob('base_*_s0') if not p.name.startswith(('base_sess_', 'base_lr3e5_', 'base_tv_'))})
    for net in nets:
        if net in KEY_OF_NET: continue
        tag = ('lr3e5_' + net) if net.startswith('vit_') else net   # ViTs: lr 3e-5 runs (2e-4 overfits)
        runs = sorted(p.name for p in D.cv5.glob(f'base_{tag}_s*') if re.fullmatch(rf'base_{re.escape(tag)}_s\d+', p.name) and D.run(p.name))
        if runs: MODELS[f'b_{net}'] = (f'{NET_LABELS.get(net, net)} (SEM only)', 'cnn', runs, None)


def fig_models(D, out):
    F = 'fig_models'
    discover_baselines(D)
    keys = [k for k in MODELS if MODELS[k][1] != 'ablation']; cv = {k: D.cv(k) for k in keys}
    cv = {k: v for k, v in cv.items() if v}
    IDX = boot_indices(cv['full'][0])
    fn_head = lambda r, idx: fold_r2(r, idx).mean()
    est = {k: boot_ci(cv[k], fn_head, IDX) for k in cv}
    for k, (pt, lo, hi) in est.items(): note(F, f'a_R2_fold_{k}', fmt_ci(pt, lo, hi) + f'  (n_runs={len(MODELS[k][2])})')
    order = sorted(cv, key=lambda k: -est[k][0])

    # session: pooled R2 for the models that have both protocols
    both = [k for k in MODELS if MODELS[k][3] and D.session(k) and D.cv(k)]
    ses = {k: D.session(k) for k in both}
    fn_pool = lambda r, idx: pooled_r2(r, idx).mean(); fn_pool_s = lambda r, idx: pooled_r2(r, idx, salts=True)
    slope = {k: (gscore(D.cv(k), fn_pool), gscore(ses[k], fn_pool)) for k in both}
    for k, (a, b) in slope.items(): note(F, f'b_pooledR2_cv_to_session_{k}', [round(float(a), 3), round(float(b), 3), round(float(b - a), 3)])
    mods = ['full', 'convnext', 'effnet', 'resnet50']
    csalt = {k: gscore(D.cv(k), fn_pool_s) for k in mods}; ssalt = {k: gscore(ses[k], fn_pool_s) for k in mods}
    for k in mods:
        note(F, f'c_pooledR2_salt_cv_{k}', dict(zip(SK, np.round(csalt[k], 3).tolist()))); note(F, f'c_pooledR2_salt_session_{k}', dict(zip(SK, np.round(ssalt[k], 3).tolist())))

    fig = plt.figure(figsize=(180 * MM, 75 * MM), constrained_layout=True)
    gs = fig.add_gridspec(1, 3, width_ratios=[1.3, 1.1, 0.95], wspace=0.06)
    # (a) forest plot, black and white
    ax = fig.add_subplot(gs[0]); n = len(order)
    ax.axvline(est['full'][0], color='#888888', lw=0.6, ls=(0, (3, 2)), zorder=1)
    for i, k in enumerate(order):
        pt, lo, hi = est[k]; y = n - 1 - i; ours = MODELS[k][1] == 'ours'
        seeds = [fn_head(r, None) for r in cv[k]]
        if len(seeds) > 1: ax.plot(seeds, [y] * len(seeds), '|', ms=4, mew=0.6, color='#9A9A9A', zorder=2)
        col = C.get(k, '#6E6E6E')
        ax.plot([lo, hi], [y, y], color=col, lw=0.8, solid_capstyle='butt', zorder=3)
        ax.plot(pt, y, marker='D' if k == 'ens' else 'o', ms=3.6 if k == 'ens' else 4, mfc=col if ours else 'white', mec=col, mew=0.8, zorder=4)
        ax.text(1.02, y, f'{pt:.3f}', transform=ax.get_yaxis_transform(), ha='left', va='center', fontsize=6.5)
    ax.set_yticks(range(n)); ax.set_yticklabels([MODELS[k][0] for k in order[::-1]])
    for lab, k in zip(ax.get_yticklabels(), order[::-1]):
        if MODELS[k][1] == 'ours': lab.set_fontweight('bold')
    ax.set_ylim(-0.6, n - 0.4); ax.set_xlim(0.45, 0.80); ax.set_xticks([0.5, 0.6, 0.7, 0.8]); ax.set_xlabel('R² (recipe-grouped CV)')
    ax.tick_params(axis='y', length=0); panel(ax, 'a')
    # (b) slope chart CV -> session, grey baselines, black full model
    ax = fig.add_subplot(gs[1])
    for yv in [0.4, 0.5, 0.6, 0.7]: ax.axhline(yv, color='#E3E3E3', lw=0.5, zorder=0)
    style = {'full': dict(color=C['full'], lw=1.4, zorder=4)}
    short = {'full': 'Full model', 'convnext': 'ConvNeXt-T', 'effnet': 'EfficientNetV2-S', 'resnet50': 'ResNet-50', 'conconly': 'Steps off, no init', 'nocrystal': 'No crystal branch', 'conconly_init': 'Steps off, init kept', 'noinit': 'No EDS init'}
    ys = [slope[k][1] for k in both]; lab_y = spread_labels(ys, 0.026, 0.39, 0.77)
    for k, ly in zip(both, lab_y):
        a, b = slope[k]; st = style.get(k, dict(color=C[k], lw=0.9, zorder=2))
        ax.plot([0, 1], [a, b], marker='o', ms=2.8, mec='white', mew=0.3, **st)
        ax.plot([1.04, 1.2], [b, ly], color='#BBBBBB', lw=0.4, zorder=1)
        ax.text(1.24, ly, f'{b - a:+.2f}'.replace('-', '−') + f'  {short[k]}', ha='left', va='center', fontsize=6.3, color='k', fontweight='bold' if k == 'full' else 'normal')
    ax.set_xticks([0, 1]); ax.set_xticklabels(['recipe-\ngrouped\nCV', 'days\nheld\nout'], fontsize=6.3); ax.set_xlim(-0.15, 3.3)
    ax.set_ylim(0.38, 0.78); ax.set_ylabel('R² (pooled)'); ax.spines['bottom'].set_visible(False); ax.tick_params(axis='x', length=0)
    panel(ax, 'b')
    # (c) per-salt dot plot: filled = recipe CV, open = sessions held out; ours black, baselines grey, marker shape = model
    ax = fig.add_subplot(gs[2]); H = len(mods) + 1.3; yt, yl = [], []
    for j, s in enumerate(SALTS):
        base = (2 - j) * H
        ax.text(0.0, base + len(mods) - 0.45, s, transform=ax.get_yaxis_transform(), ha='left', va='bottom', fontsize=6.8, fontweight='bold')
        for i, k in enumerate(mods):
            y = base + len(mods) - 1 - i; yt.append(y); yl.append(short[k])
            ax.plot([ssalt[k][j], csalt[k][j]], [y, y], color='#CCCCCC', lw=0.6, zorder=1)
            ax.plot(csalt[k][j], y, 'o', ms=3.6, mfc=C[k], mec=C[k], mew=0.8, zorder=3)
            ax.plot(ssalt[k][j], y, 'o', ms=3.6, mfc='white', mec=C[k], mew=0.8, zorder=3)
        if j < 2: ax.axhline(base - 0.75, color='#E3E3E3', lw=0.5)
    ax.set_yticks(yt); ax.set_yticklabels(yl, fontsize=6); ax.tick_params(axis='y', length=0)
    ax.set_ylim(-0.7, 3 * H - 0.4); ax.set_xlim(0.25, 1.0); ax.set_xticks([0.4, 0.6, 0.8, 1.0]); ax.spines['left'].set_visible(False)
    ax.set_xlabel('R² per salt (pooled)')
    hs = [Line2D([], [], marker='o', color='k', ls='', ms=3.6, mew=0.7), Line2D([], [], marker='o', color='k', ls='', ms=3.6, mew=0.7, mfc='white')]
    ax.legend(hs, ['recipe-grouped CV', 'days held out'], loc='lower center', bbox_to_anchor=(0.5, 1.0), ncol=2, fontsize=5.8, handletextpad=0.2, columnspacing=0.8, borderaxespad=0.1)
    panel(ax, 'c')
    save(fig, out, F)


# ----------------------------------------------------------------------------------------------------------------- figure 2
def fig_ablation(D, out):
    F = 'fig_ablation'
    A = json.loads(D.abl.read_text())
    gs_ = [(g, n) for g, n in ABL if g in A and A[g].get('delta_vs_v5')]
    v5_runs = MODELS['full'][2]; v5 = D.group(v5_runs)
    runs = {g: [r for r in [f'abl10_{g}'] + [f'abl10_{g}_s{s}' for s in range(1, 5)]] for g, _ in gs_}
    # per-salt dR2 (headline fold-mean, mean over seeds) from the npz files
    fsalt = lambda rs: np.mean([fold_r2(r, salts=True) for r in rs], 0)
    ref_salt = fsalt(v5); dsalt = {g: fsalt(D.group(runs[g])) - ref_salt for g, _ in gs_}
    note(F, 'full_model_R2_salt_foldmean', dict(zip(SK, np.round(ref_salt, 3).tolist())))
    for g, _ in gs_:
        note(F, f'a_dR2_{g}', dict(delta=A[g]['delta_vs_v5']['delta'], ci95=A[g]['delta_vs_v5']['ci95'], n_seeds=A[g]['n_seeds']))
        note(F, f'c_dR2_salt_{g}', dict(zip(SK, np.round(dsalt[g], 3).tolist())))
    # per-step metrics per seed (fold means)
    mets = [('drop_iou', 'Droplet IoU', lambda m: m.get('drop_iou')), ('map_r', 'Map r', lambda m: (m.get('img_r') or {}).get('s4')),
            ('seed_P', 'Seed precision', lambda m: m.get('seed_precision')), ('area_r', 'Region area r', lambda m: (m.get('region_comp_r') or {}).get('area_r')),
            ('phase_bacc', 'Phase bal. acc.', lambda m: m.get('phase_bacc'))]

    def seed_vals(rlist, fn):
        v = []
        for r in rlist:
            M = D.metrics(r)
            if not M: continue
            x = [fn(m) for m in M]; x = [t for t in x if t is not None and np.isfinite(t)]
            if x: v.append(float(np.mean(x)))
        return v
    SV = {'v5': {k: seed_vals(v5_runs, fn) for k, _, fn in mets}}
    for g, _ in gs_: SV[g] = {k: seed_vals(runs[g], fn) for k, _, fn in mets}
    for g in SV:
        note(F, f'b_metrics_{g}', {k: (np.round(v, 3).tolist() if v else None) for k, v in SV[g].items()})

    # rows top to bottom: the full model, then the three component groups (as in Table 3), each under an italic header row
    GRP = [('EDS supervision', ['noinit', 'conconly_init', 'conconly', 'nomap_init', 'nomap']),
           ('Concentration head', ['nosem', 'nostats', 'noconcept', 'meanpool']),
           ('Crystal branch', ['nocrystal', 'fixeddisk', 'iters1', 'cellpose', 'noradial'])]
    have = {g for g, _ in gs_}; names = {'v5': 'Full model', **dict(gs_)}
    rows, band = ['v5'], []
    for t, items in GRP:
        y0 = len(rows); rows.append('hdr:' + t); rows += [g for g in items if g in have]; band.append((y0, len(rows) - 1))
    rows += [g for g, _ in gs_ if g not in rows]
    ny = len(rows); Y = {g: ny - 1 - i for i, g in enumerate(rows)}
    hdr = lambda g: g.startswith('hdr:')
    def shade(ax):   # alternate light bands behind the groups, shared by all panels
        for b, (a0, a1) in enumerate(band):
            if b % 2 == 0: ax.axhspan(Y[rows[a1]] - 0.5, Y[rows[a0]] + 0.5, color='#F1F3F6', lw=0, zorder=0)
    fig = plt.figure(figsize=(180 * MM, (24 + 5.6 * ny) * MM), constrained_layout=True)
    gs = fig.add_gridspec(1, 1 + len(mets) + 1, width_ratios=[1.3] + [0.5] * len(mets) + [0.9], wspace=0.04)
    # (a) dR2 forest
    ax = fig.add_subplot(gs[0]); tidy(ax); shade(ax)
    ax.axvline(0, color=INK, lw=0.7, zorder=2)
    for g in rows:
        y = Y[g]
        if hdr(g): continue
        if g == 'v5':
            ax.text(0, y, 'reference', ha='center', va='center', fontsize=6.2, color=GREY, bbox=dict(fc='white', ec='none', pad=1)); continue
        d, (lo, hi) = A[g]['delta_vs_v5']['delta'], A[g]['delta_vs_v5']['ci95']
        col = C['convnext'] if hi < 0 else (C['swin'] if lo > 0 else '#6E6E6E')
        v5m = np.mean(A['v5']['per_seed_R2']); sd = np.array(A[g]['per_seed_R2']) - v5m
        ax.scatter(sd, [y] * len(sd), s=7, facecolor='white', edgecolor=col, lw=0.5, zorder=3)
        ax.plot([lo, hi], [y, y], color=col, lw=1.2, solid_capstyle='butt', zorder=4); ax.plot(d, y, 'o', ms=4.5, color=col, mec='white', mew=0.4, zorder=5)
        ax.text(1.03, y, f'{d:+.3f}'.replace('-', '−'), transform=ax.get_yaxis_transform(), ha='left', va='center', fontsize=6.2,
                color=col if col != '#6E6E6E' else INK, fontweight='bold' if col != '#6E6E6E' else 'normal')
    ax.set_yticks([Y[g] for g in rows]); ax.set_yticklabels([g[4:] if hdr(g) else names[g] for g in rows]); ax.tick_params(axis='y', length=0)
    for g, t in zip(rows, ax.get_yticklabels()):
        if g == 'v5': t.set_fontweight('bold')
        if hdr(g): t.set_fontstyle('italic'); t.set_color('#555555')
    ax.set_ylim(-0.6, ny - 0.4); ax.set_xlim(-0.095, 0.035); ax.set_xticks([-0.08, -0.04, 0, 0.03]); ax.set_xticklabels(['−0.08', '−0.04', '0', '0.03'])
    ax.set_xlabel('ΔR² vs full model (95% CI)'); ax.set_title('Concentration R²', fontsize=6.8, pad=12)
    ax.tick_params(axis='x', labelsize=5.8)
    panel(ax, 'a', x=-0.75)
    # (b) per-step metrics, one strip per metric
    axes_b = []
    mets = [(k, lab.replace(' ', '\n', 1), fn) for k, lab, fn in mets]
    for j, (k, lab, _) in enumerate(mets):
        ax = fig.add_subplot(gs[1 + j], sharey=axes_b[0] if axes_b else None); axes_b.append(ax); tidy(ax); shade(ax)
        ref = SV['v5'][k]
        if ref: ax.axvspan(min(ref), max(ref), color=C['full'], alpha=0.15, lw=0, zorder=0); ax.axvline(np.mean(ref), color=C['full'], lw=0.6, zorder=1)
        for g in rows:
            if hdr(g): continue
            y = Y[g]; v = SV[g][k]
            if not v: ax.text(0.5, y, 'n/a', transform=ax.get_yaxis_transform(), ha='center', va='center', fontsize=6, color=GREY); continue
            col = C['full'] if g == 'v5' else INK
            ax.scatter(v, [y] * len(v), s=9, facecolor=col if g == 'v5' else 'white', edgecolor=col, lw=0.6, zorder=3)
        ax.set_title(lab, fontsize=6.8, pad=12); ax.tick_params(axis='y', length=0, labelleft=False); ax.spines['left'].set_visible(False)
        allv = np.concatenate([SV[g][k] for g in rows if not hdr(g) and SV[g][k]]); lo, hi = allv.min(), allv.max(); pad = 0.08 * (hi - lo + 1e-6)
        ax.set_xlim(lo - pad, hi + pad); ax.xaxis.set_major_locator(matplotlib.ticker.MaxNLocator(3))
        ax.tick_params(axis='x', labelsize=5.8)
    axes_b[0].set_ylim(-0.6, ny - 0.4); panel(axes_b[0], 'b', x=-0.45)
    # (c) per-salt dR2 heatmap (header rows left blank)
    ax = fig.add_subplot(gs[-1])
    M = np.ma.masked_invalid(np.array([[0, 0, 0] if g == 'v5' else ([np.nan] * 3 if hdr(g) else dsalt[g]) for g in rows], float))
    vmax = max(0.05, float(np.abs(M).max()))
    cmap = matplotlib.colormaps['RdBu'].copy(); cmap.set_bad('white')
    im = ax.imshow(M, cmap=cmap, norm=TwoSlopeNorm(0, -vmax, vmax), aspect='auto', extent=(-0.5, 2.5, -0.5, ny - 0.5), origin='upper')
    for i, g in enumerate(rows):
        if hdr(g): continue
        for j in range(3):
            v = M[i, j]; ax.text(j, ny - 1 - i, '0' if g == 'v5' else f'{v:+.2f}'.replace('-', '−'), ha='center', va='center', fontsize=6.2,
                                 color='white' if abs(v) > 0.6 * vmax else INK)
    ax.set_xticks(range(3)); ax.set_xticklabels(SALTS); ax.set_yticks([]); ax.tick_params(length=0); ax.spines[:].set_visible(False)
    ax.set_title('ΔR² per salt', fontsize=6.8, pad=12)
    cb = fig.colorbar(im, ax=ax, orientation='horizontal', fraction=0.035, pad=0.02, aspect=16); cb.ax.tick_params(labelsize=5.8, length=2); cb.outline.set_linewidth(0.4)
    panel(ax, 'c', x=-0.08)
    save(fig, out, F)


# ----------------------------------------------------------------------------------------------------------------- figure 3
def fig_predictions(D, out):
    F = 'fig_predictions'
    E = D.cv('ens')[0]; Ps = np.concatenate([to_salts(E[f][0]) for f in range(5)]); Ys = np.concatenate([to_salts(E[f][1]) for f in range(5)])
    r2f = fold_r2(E, salts=True); mae = np.abs(Ps - Ys).mean(0)
    fig = plt.figure(figsize=(180 * MM, 60 * MM), constrained_layout=True)
    gs = fig.add_gridspec(1, 4, width_ratios=[1, 1, 1, 1.6], wspace=0.05)
    rng = np.random.default_rng(0); stats = {}
    for j in range(3):
        ax = fig.add_subplot(gs[j]); tidy(ax, 'both'); lv = np.array(LEVELS[j])
        data = [Ps[np.isclose(Ys[:, j], l), j] for l in lv]
        vp = ax.violinplot(data, positions=lv, widths=0.2, showextrema=False, showmedians=False, points=100)
        for b in vp['bodies']: b.set_facecolor(C_SALT[j]); b.set_edgecolor('none'); b.set_alpha(0.28)
        ax.scatter(Ys[:, j] + rng.uniform(-0.045, 0.045, len(Ys)), Ps[:, j], s=2.5, color=C_SALT[j], alpha=0.25, lw=0, zorder=2)
        mu = np.array([d.mean() for d in data]); sd = np.array([d.std(ddof=1) for d in data])
        ax.errorbar(lv, mu, yerr=sd, fmt='o', ms=3.2, color=INK, ecolor=INK, elinewidth=0.8, capsize=1.8, capthick=0.8, zorder=4)
        ax.plot([0, 2.5], [0, 2.5], ls=(0, (3, 2)), color=GREY, lw=0.8, zorder=1)
        ax.set_xlim(0, 2.3); ax.set_ylim(0, 2.6); ax.set_xticks(lv); ax.set_xticklabels([f'{l:g}'.lstrip('0') if l < 1 else f'{l:g}' for l in lv], fontsize=5.6)
        ax.set_xlabel(f'True {SALTS[j]} (mM)'); ax.set_title(SALTS[j], pad=3)
        ax.text(0.04, 0.97, f'R² = {r2f[j]:.2f}\nMAE = {mae[j]:.2f} mM', transform=ax.transAxes, va='top', ha='left', fontsize=6.5)
        if j == 0: ax.set_ylabel('Predicted (mM)')
        panel(ax, 'abc'[j], x=-0.26 if j == 0 else -0.14)
        stats[SK[j]] = dict(R2_foldmean=round(float(r2f[j]), 3), MAE_mM=round(float(mae[j]), 3),
                            level_mean=dict(zip(map(str, lv), np.round(mu, 3).tolist())), level_sd=dict(zip(map(str, lv), np.round(sd, 3).tolist())))
    for s, v in stats.items(): note(F, f'abc_{s}', v)
    # (d) bias and MAE per design level
    sub = gs[3].subgridspec(2, 1, hspace=0.1); ax1 = fig.add_subplot(sub[0]); ax2 = fig.add_subplot(sub[1], sharex=ax1)
    tidy(ax1, 'y'); tidy(ax2, 'y'); ax1.axhline(0, color=INK, lw=0.6)
    for j in range(3):
        lv = np.array(LEVELS[j]); k = [np.isclose(Ys[:, j], l) for l in lv]
        bias = [(Ps[m, j] - Ys[m, j]).mean() for m in k]; mae_l = [np.abs(Ps[m, j] - Ys[m, j]).mean() for m in k]
        ax1.plot(lv, bias, '-o', color=C_SALT[j], ms=3, mec='white', mew=0.4, label=SALTS[j]); ax2.plot(lv, mae_l, '-o', color=C_SALT[j], ms=3, mec='white', mew=0.4)
        note(F, f'd_bias_{SK[j]}', dict(zip(map(str, lv), np.round(bias, 3).tolist()))); note(F, f'd_MAE_{SK[j]}', dict(zip(map(str, lv), np.round(mae_l, 3).tolist())))
    ax1.set_title('Error per design level', pad=3); ax1.set_ylabel('Bias (mM)'); ax2.set_ylabel('MAE (mM)'); ax2.set_xlabel('Design level (mM)'); ax1.tick_params(labelbottom=False)
    ax1.set_xticks([0.5, 1, 1.5, 2]); ax1.set_xticklabels(['0.5', '1', '1.5', '2']); ax2.set_xticks([0.25, 0.75], minor=True)
    ax2.legend(*ax1.get_legend_handles_labels(), loc='upper left', ncol=1, handlelength=1.2, borderaxespad=0.2, labelspacing=0.2); ax1.set_ylim(-0.6, 0.3); ax2.set_ylim(0, 0.6)
    panel(ax1, 'd', x=-0.3)
    save(fig, out, F)


# ----------------------------------------------------------------------------------------------------------------- figure 4
# ----------------------------------------------------------------------------------------------------------------- figure 5
def fig_analysis(D, out):
    F = 'fig_analysis'
    z = np.load(D.an / 'infer_e2e_v10.npz', allow_pickle=True); rc = (np.arange(10) + 0.5) / 10
    fig = plt.figure(figsize=(180 * MM, 65 * MM), constrained_layout=True)
    outer = fig.add_gridspec(2, 1, height_ratios=[1, 1.2], hspace=0.1)
    gs0 = outer[0].subgridspec(1, 7, wspace=0.05); gs1 = outer[1].subgridspec(1, 4, width_ratios=[1, 1, 1, 1.25], wspace=0.08)
    # (a) radial profiles
    axes = []; med_r = {}
    for i, el in enumerate(EL):
        ax = fig.add_subplot(gs0[i], sharey=axes[0] if axes else None); axes.append(ax); tidy(ax, 'y')
        pp, pt = z['prof_pred'][:, i], z['prof_true'][:, i]
        npp = pp / np.maximum(pp.mean(1, keepdims=True), 1e-6); npt = pt / np.maximum(pt.mean(1, keepdims=True), 1e-6)
        ax.fill_between(rc, np.percentile(npt, 25, 0), np.percentile(npt, 75, 0), color=GREY, alpha=0.3, lw=0)
        ax.plot(rc, np.median(npt, 0), color='#555555', lw=1.3, label='EDS'); ax.plot(rc, np.median(npp, 0), color=C['full'], lw=1.3, label='predicted')
        ax.fill_between(rc, np.percentile(npp, 25, 0), np.percentile(npp, 75, 0), color=C['full'], alpha=0.18, lw=0)
        r = [pearsonr(a, b)[0] for a, b in zip(npp, npt) if a.std() > 0 and b.std() > 0]; med_r[el] = round(float(np.median(r)), 3)
        ax.set_title(f'{el}   r = {med_r[el]:.2f}', pad=2, fontsize=6.8); ax.set_xlim(0, 1); ax.set_xticks([0, 0.5, 1])
        if i: ax.tick_params(labelleft=False)
        if i == 3: ax.set_xlabel('Normalised radius (0 centre, 1 rim)')
    axes[0].set_ylabel('Rel. intensity'); axes[0].legend(loc='upper left', handlelength=1.2, borderaxespad=0.1, fontsize=6)
    note(F, 'a_median_droplet_r', med_r); panel(axes[0], 'a', x=-0.5)
    # (b) phase area fraction vs salt level
    Ys = to_salts(z['target']); fr = z['phase_frac'] * 100; rho = {}
    for j in range(3):
        ax = fig.add_subplot(gs1[j]); tidy(ax, 'y'); lv = np.array(LEVELS[j]); rho[SK[j]] = {}; ends, labs = [], []
        for k in range(3):
            sel = [np.isclose(Ys[:, j], l) for l in lv]; m = [fr[s, k].mean() for s in sel]; se = [fr[s, k].std(ddof=1) / np.sqrt(s.sum()) for s in sel]
            rs = spearmanr(Ys[:, j], fr[:, k])[0]; rho[SK[j]][PH[k]] = round(float(rs), 3)
            ax.errorbar(lv, m, yerr=se, fmt='-o', color=C_PHASE[k], ms=2.8, mec='white', mew=0.4, lw=1.1, elinewidth=0.7, capsize=1.5)
            ends.append(m[-1]); labs.append(f'{PH[k]}  ρ = {rs:+.2f}'.replace('-', '−')); hi_k = max(np.add(m, se)); top_all = max(top_all, hi_k) if k else hi_k
        top = 1.12 * top_all; ax.set_ylim(0, top)
        for k, ly in enumerate(spread_labels(ends, 0.1 * top, 0.05 * top, 0.95 * top)):   # direct labels at the right end of each line
            ax.text(2.1, ly, labs[k], color=C_PHASE[k], fontsize=5.4, va='center', ha='left')
        ax.set_xlabel(f'{SALTS[j]} (mM)'); ax.set_xticks(lv); ax.set_xticklabels([f'{l:g}'.lstrip('0') if l < 1 else f'{l:g}' for l in lv], fontsize=5.3); ax.set_xlim(0.1, 3.4)
        if j == 0: ax.set_ylabel('Area fraction (%)'); panel(ax, 'b', x=-0.3)
    note(F, 'b_spearman_phase_vs_salt', rho)
    # (c) interventions
    def r2s(P):
        return np.mean([r2(to_salts(P[z['fold'] == f]), to_salts(z['target'][z['fold'] == f])) for f in range(5)], 0)
    conds = [('conc', 'predicted maps'), ('conc_true_MgS', 'true Mg, S maps'), ('conc_true_maps', 'true maps (7)'), ('conc_swap_maps', 'swapped maps')]
    V = np.array([r2s(z[k]) for k, _ in conds]); note(F, 'c_intervention_R2_salt', {k: dict(zip(SK, np.round(V[i], 3).tolist())) for i, (k, _) in enumerate(conds)})
    ax = fig.add_subplot(gs1[3]); tidy(ax, 'y')
    C_INT = [C['full'], '#B9B9B9', '#6E6E6E', C['resnet50']]; w = 0.2
    for i, (_, lab) in enumerate(conds):
        x = np.arange(3) + (i - 1.5) * w
        ax.bar(x, V[i], w * 0.92, color=C_INT[i], label=lab, zorder=2)
    ax.set_xticks(range(3)); ax.set_xticklabels(SALTS); ax.tick_params(axis='x', length=0)
    ax.set_ylabel('R² (fold mean)'); ax.set_ylim(0, 1.0); ax.set_xlim(-0.5, 2.5)
    ax.legend(loc='upper center', bbox_to_anchor=(0.5, 1.02), ncol=2, fontsize=5.6, handlelength=1.0, columnspacing=0.8, handletextpad=0.35, borderaxespad=0)
    ax.set_ylim(0, 1.32); ax.set_yticks([0, 0.25, 0.5, 0.75, 1.0]); ax.spines['left'].set_bounds(0, 1.0)
    panel(ax, 'c', x=-0.42)
    save(fig, out, F)


# ----------------------------------------------------------------------------------------------------------------- figure 6
# ----------------------------------------------------------------------------------------------------------------- figure 7: radars
ABL_C = {'noinit': '#CC3311', 'conconly_init': '#332288', 'conconly': '#EE6677', 'nomap': '#228833', 'nocrystal': '#CCBB44', 'noradial': '#66CCEE', 'fixeddisk': '#AA3377', 'cellpose': '#8C8C8C'}


def radar(ax, names, series, ranges, highlight=(), fontsize=6):
    """series: list of (label, values, style dict); values already in original units; ranges: list of (lo, hi) per axis (larger = better)"""
    m = len(names); ang = np.linspace(0, 2 * np.pi, m, endpoint=False)
    ax.set_theta_offset(np.pi / 2); ax.set_theta_direction(-1); ax.set_ylim(0, 1.0); ax.set_yticks([0.25, 0.5, 0.75, 1.0]); ax.set_yticklabels([])
    ax.grid(color='#DDDDDD', lw=0.5); ax.spines['polar'].set_visible(False); ax.set_xticks(ang); ax.set_xticklabels([])
    for a, n, (lo, hi) in zip(ang, names, ranges):   # axis name + its range (small grey) at the spoke end, anchored away from the circle
        sx, cy = np.sin(a), np.cos(a)
        ha = 'center' if abs(sx) < 0.15 else ('left' if sx > 0 else 'right'); va = 'bottom' if cy > 0.15 else ('top' if cy < -0.15 else 'center')
        rng = f'{lo:.2f}–{hi:.2f}'.replace('-', '−'); top = va == 'bottom'   # at the top spoke the range sits between circle and name
        ax.annotate(n, (a, 1.07), xytext=(0, 7 if top else 0), textcoords='offset points', ha=ha, va=va, fontsize=fontsize, annotation_clip=False)
        ax.annotate(rng, (a, 1.07), xytext=(0, 0 if top else -7.5), textcoords='offset points', ha=ha, va='bottom' if top else 'top',
                    fontsize=4.8, color='#777777', annotation_clip=False)
    for label, vals, st in series:
        v = np.array([(x - lo) / (hi - lo) if x is not None and np.isfinite(x) else np.nan for x, (lo, hi) in zip(vals, ranges)])
        if np.isnan(v).all(): continue
        vv = np.r_[v, v[0]]; aa = np.r_[ang, ang[0]]
        ax.plot(aa, vv, label=label, **st)
        if label in highlight: ax.fill(aa[~np.isnan(vv)], vv[~np.isnan(vv)], color=st['color'], alpha=0.08, lw=0)
    ax.tick_params(axis='x', labelsize=fontsize)


def axis_ranges(M, margin=0.05):
    """per column: [min - margin*(max-min), max + margin*(max-min)] over the models (NaN ignored), floor of 0.005 on the margin"""
    out = []
    for j in range(M.shape[1]):
        c = M[:, j][np.isfinite(M[:, j])]; lo, hi = c.min(), c.max(); pad = max(margin * (hi - lo), 0.005); out.append((lo - pad, hi + pad))
    return out


def fig_radar(D, out):
    F = 'fig_radar'
    T = json.loads((D.an / 'tables.json').read_text()); A = json.loads(D.abl.read_text())
    span = {s: max(l) - min(l) for s, l in zip(SK, LEVELS)}   # design range per salt for the normalised MAE
    def metrics6(v):
        nmae = np.mean([v['MAE_salt'][s] / span[s] for s in SK])
        return [v['R2_salt']['NaHCO3'], v['R2_salt']['CaCl2'], v['R2_salt']['MgSO4'], v['hardness_acc'], 1 - nmae, v.get('R2_seed_ensemble', v['R2'])]
    names6 = ['R² NaHCO$_3$', 'R² CaCl$_2$', 'R² MgSO$_4$', 'Hardness acc.', '1 − norm. MAE', 'Seed-ens. R²']
    tkey = {'Ours (full model)': 'full', 'Ours, 7-run ensemble': 'ens', 'Staged pipeline (maps -> regressor)': 'staged', 'ResNet-50': 'resnet50', 'EfficientNetV2-S': 'effnet',
            'ConvNeXt-T': 'convnext', 'ViT-S/16 (lr 3e-5)': 'vit', 'Swin-T': 'swin'}
    ABL_LABELS = {'Ours, no crystal branch', 'Ours, step losses off, no init', 'EfficientNetV2-S, train+val', 'ConvNeXt-T, train+val', 'Ours, step losses off (init kept)', 'Ours, no EDS-pretrained init', 'Ours, no SEM branch'}   # ablation variants belong to panel (c)
    for lab in T['cv5']:   # any model that is new in tables.json gets a neutral style
        if lab not in tkey and lab not in ABL_LABELS: tkey[lab] = 'b_' + lab
    tkey.pop('Ours, 7-run ensemble', None)   # single models only; the ensemble is reported in the text as the deployed system
    SHOWN = ['full', 'staged', 'convnext', 'effnet', 'swin', 'b_DINOv2 ViT-S/14 (lr 3e-5)']   # coloured; every other baseline is a thin grey line
    def style(k):
        if k == 'full': return dict(color=C['full'], lw=1.6, zorder=6)
        if k not in SHOWN: return dict(color='#C4C4C4', lw=0.55, zorder=2)
        return dict(color=C.get(k, '#6E6E6E'), lw=0.9, ls=(0, (3, 1.5)) if k == 'staged' else '-', zorder=4)
    fig = plt.figure(figsize=(180 * MM, 68 * MM), constrained_layout=True)
    axes = [fig.add_subplot(1, 3, i + 1, projection='polar') for i in range(3)]
    handles = {}; n_other = set()
    # (a) CV, (b) session
    for ax, split, letter in [(axes[0], 'cv5', 'a'), (axes[1], 'session', 'b')]:
        rows = [(lab, v) for lab, v in T[split].items() if lab in tkey and lab not in ABL_LABELS]
        M = np.array([metrics6(v) for _, v in rows]); R = axis_ranges(M); series = []
        for (lab, v), vals in sorted(zip(rows, M), key=lambda r: tkey[r[0][0]] in SHOWN):   # grey lines first, underneath
            k = tkey[lab]; name = MODELS[k][0] if k in MODELS else lab.replace(' (lr 3e-5)', '')
            series.append((name, vals, style(k)))
            if k in SHOWN: handles[k] = (name, Line2D([], [], **style(k)))
            else: n_other.add(k)
            note(F, f'{letter}_{split}_{k}', dict(zip(['R2_NaHCO3', 'R2_CaCl2', 'R2_MgSO4', 'hardness_acc', 'one_minus_nMAE', 'seed_ens_R2'], np.round(vals, 3).tolist())))
        note(F, f'{letter}_{split}_axis_ranges', {n: [round(float(lo), 3), round(float(hi), 3)] for n, (lo, hi) in zip(['R2_NaHCO3', 'R2_CaCl2', 'R2_MgSO4', 'hardness_acc', 'one_minus_nMAE', 'seed_ens_R2'], R)})
        radar(ax, names6, series, R, highlight=[MODELS['full'][0]])
        ax.set_title('Baselines, recipe-grouped CV' if split == 'cv5' else 'Baselines, imaging days held out', pad=24, fontsize=7); panel(ax, letter)
    handles = dict(handles[k] for k in SHOWN if k in handles); handles[f'Other SEM-only baselines ({len(n_other)})'] = Line2D([], [], **style('other'))
    # (c) ablations: five per-step metrics + concentration R2 (means over seeds from ablation_pooled.json)
    mk = [('drop_iou', 'Droplet IoU'), ('map_r_s4', 'Map r'), ('seed_P', 'Seed precision'), ('area_r', 'Region area r'), ('phase_bacc', 'Phase bal. acc.'), ('R2', 'Conc. R²')]
    rows = [('v5', 'Full model (reference)')] + [(g, n) for g, n in ABL if g in A and g in RADAR_ABL]
    M = np.array([[A[g][k][0] if A[g].get(k) else np.nan for k, _ in mk] for g, _ in rows]); R = axis_ranges(M); series = []; hs2 = {}
    for (g, n), vals in zip(rows, M):
        st = dict(color=C['full'], lw=1.6, zorder=6) if g == 'v5' else dict(color=ABL_C[g], lw=0.85, zorder=3)
        series.append((n, vals, st)); hs2[n] = Line2D([], [], **st)
        note(F, f'c_{g}', {k: (None if not np.isfinite(x) else round(float(x), 3)) for (k, _), x in zip(mk, vals)})
    note(F, 'c_axis_ranges', {k: [round(float(lo), 3), round(float(hi), 3)] for (k, _), (lo, hi) in zip(mk, R)})
    radar(axes[2], [n for _, n in mk], series, R, highlight=['Full model (reference)']); axes[2].set_title('Ablations, every step (recipe-grouped CV)', pad=24, fontsize=7); panel(axes[2], 'c')
    for ax in axes[:2]: ax.title.set_position((0.5, 1.0))
    layout(fig, bottom=0.2)
    lg1 = fig.legend(list(handles.values()), list(handles.keys()), loc='lower center', bbox_to_anchor=(0.34, 0.0), ncol=2, fontsize=5.8, handlelength=1.6, columnspacing=1.0, labelspacing=0.3, borderaxespad=0); lg1.set_in_layout(False)
    lg2 = fig.legend(list(hs2.values()), list(hs2.keys()), loc='lower center', bbox_to_anchor=(0.835, 0.0), ncol=2, fontsize=5.8, handlelength=1.6, columnspacing=0.8, labelspacing=0.3, borderaxespad=0); lg2.set_in_layout(False)
    save(fig, out, F)


# ----------------------------------------------------------------------------------------------------------------- main
def main():
    ap = argparse.ArgumentParser(); ap.add_argument('--local', help='flat input directory (see docstring)'); ap.add_argument('--out'); ap.add_argument('--only', nargs='*')
    a = ap.parse_args()
    if a.local:
        L = Path(a.local); D = Data(L, L / 'cv5', L / 'samples.csv', L / 'ablation_pooled.json'); out = Path(a.out or L / 'figures_v2')
    else:
        ROOT = Path(__file__).resolve().parents[1]
        D = Data(ROOT / 'results/analysis', ROOT / 'results/cv5', str(Path(os.environ.get('COFFEE_DATASET_ROOT') or Path(os.environ.get('COFFEE_ROOT') or Path(__file__).resolve().parents[3]).parent / 'CoffeeRing_Crystallization_Dataset') / 'metadata/samples.csv'))
        out = Path(a.out or ROOT / 'manuscript/e2e/figures')
    out.mkdir(parents=True, exist_ok=True)
    figs = dict(models=fig_models, ablation=fig_ablation, predictions=fig_predictions, analysis=fig_analysis, radar=fig_radar)
    for name, fn in figs.items():
        if a.only and name not in a.only: continue
        fn(D, out)
    nf = out / 'figures_v2_numbers.json'   # merge, so that --only keeps the numbers of the other figures
    old = json.loads(nf.read_text()) if nf.exists() else {}
    nf.write_text(json.dumps({**old, **NUM}, indent=1))


if __name__ == '__main__':
    main()
