#!/usr/bin/env python
"""Revision: fig_models, fig_ablation, fig_predictions, fig_analysis, fig_radar.

Adapted copy of scripts/make_figures_v2.py (the plotting script of the first submission): same style helpers and
palette, revision runs only.

_figfix copy of make_figures_rev_results.py: the only change is in fig_analysis(b), where the phase names (gypsum,
halite, other) and the phase colours are those of the image figures (PH_COL of img_common.py).

_legib copy of make_figures_rev_results_figfix.py: legibility only. Smallest base font 6.4 pt in the 180 mm figures
(6.2 pt at the 173.9 mm text width) and 7.0 pt in fig_analysis (included at 0.9 of the text width: 6.1 pt); sub- and
superscripts at 0.8 of the base; taller canvases and re-spaced panels. Plotted values are unchanged. The only wording
change: fig_analysis(c) no longer prints "pre-specified" next to G (G was defined after the primary results were known,
protocol amendment 14); it reads "(indicator G)" and "(main indicator)".

Run with cwd = revision/work
    PYTHONDONTWRITEBYTECODE=1 COFFEE_PRECACHE=/nonexistent/x python scripts/rev_figs/make_figures_rev_results.py [--only ...]

Reads only
    results/cv5/<run>/fold*/pred_test.npz                         (ensemble predictions for fig_predictions)
    results/rev_extra/main_recipe_s*/fold*/identity.npz           (radial profiles and phase shares for fig_analysis)
    results/rev_eval/{primary,secondary}.json
    results/rev_eval_extra/{numbers_rev,interventions,levels,reference}.json
Writes only
    ../manuscript_rev/figures/fig_{models,ablation,predictions,analysis,radar}.{pdf,png}
    ../manuscript_rev/figures/figures_results_plotted.json        (every value read back from the drawn artists; input of
                                                                  check_figures_rev_results.py)
"""
import argparse
import json
import os
import sys
from pathlib import Path

sys.dont_write_bytecode = True
os.environ['COFFEE_PRECACHE'] = '/nonexistent/x'

import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.patches import Patch
from matplotlib.colors import TwoSlopeNorm, to_hex
from matplotlib.collections import PathCollection
from matplotlib.image import AxesImage
from matplotlib.text import Text
from matplotlib.transforms import blended_transform_factory

ROOT = Path(__file__).resolve().parents[2]                       # revision/work
sys.path.insert(0, str(ROOT / 'scripts/rev'))
from eval_common import ELEMENTS, Meta, Split, load_group        # noqa: E402  (read only; no bytecode written)
from eval_config import load_config                              # noqa: E402

# ----------------------------------------------------------------------------------------------------------------- constants
SK = ['NaHCO3', 'CaCl2', 'MgSO4']
SLAB = {'NaHCO3': 'NaHCO$_3$', 'CaCl2': 'CaCl$_2$', 'MgSO4': 'MgSO$_4$'}
ORDER = ['CaCl2', 'MgSO4', 'NaHCO3']                              # NaHCO3 (confounded with imaging session) shown apart
SIDX = {s: i for i, s in enumerate(SK)}
LEVELS = {'NaHCO3': [0.25, 0.5, 0.75, 1.0, 2.0], 'CaCl2': [0.5, 0.75, 1.0, 1.5, 2.0], 'MgSO4': [0.25, 0.5, 0.75, 1.0, 2.0]}
MM = 1 / 25.4
OURS = 'Ours (single model)'

# colour-blind-safe palette of the first submission
C = dict(full='#0077BB', ens='#0B3C6E', staged='#6E6E6E')
BCOL = {'ResNet-50': '#EE7733', 'ConvNeXt-T': '#CC3311', 'EfficientNetV2-S': '#AA3377', 'ViT-S/16': '#33BBEE', 'Swin-T': '#009988',
        'ResNet-101': '#661100', 'DenseNet-121': '#997700', 'RegNetY-3.2GF': '#6699CC', 'EfficientNet-B4': '#999933',
        'ConvNeXt-S': '#BB5566', 'DINOv2 ViT-S/14': '#DDAA33'}
C_SALT = {'NaHCO3': '#3B6FB6', 'CaCl2': '#228833', 'MgSO4': '#EE6677'}
PH = ['gypsum', 'halite', 'other']                               # classes named by chemistry, not mineral identifications
C_PHASE = ['#E64033', '#338CE6', '#F2CC26']                      # lines and markers: PH_COL of img_common.py (image figures)
C_PHASE_TXT = ['#E64033', '#338CE6', '#8A6D00']                  # label text: the yellow of 'other' darkened to stay readable
GREY, INK = '#9A9A9A', '#222222'
C_NEG, C_POS, C_NS = '#CC3311', '#009988', '#6E6E6E'
C_BAND = '#FCEBB6'                                                # pre-specified primary comparison
C_CONC, C_BYP = '#0077BB', '#EE7733'

BASELINES = list(BCOL)
CONTROLS = ['No global bypass', 'No global bypass, concept gradient cut', 'No crystal branch', 'No EDS-pretrained init',
            'Step losses off, no init', 'Step losses off, init kept', 'No SEM branch']

# ablation rows, as in tab_ablation_rev.tex: (run id, row name)
ABL = [('EDS supervision', [('noinit', 'No EDS init'), ('conconly_init', 'No step losses'), ('conconly', 'No step losses, no init'),
                            ('nomap_init', 'No map loss'), ('nomap', 'No map loss, no init')]),
       ('Concentration head', [('nosem', 'No SEM branch'), ('nostats', 'No ring statistics'), ('noconcept', 'No concept CNN'), ('meanpool', 'Mean pooling')]),
       ('Global bypass', [('noglobal', 'No global bypass'), ('noglobal_detach', 'No global bypass, concept gradient cut')]),
       ('Crystal branch', [('nocrystal', 'No crystal branch'), ('fixeddisk', 'Fixed disks'), ('iters1', 'One growth round'),
                           ('cellpose', 'Cellpose seeds'), ('noradial', 'No radial prior')]),
       ('Window radius$^\\dagger$', [('r6', 'Window radius 6'), ('r15', 'Window radius 15'), ('r20', 'Window radius 20')]),
       ('Hot-spot threshold$^\\dagger$', [('z3', 'Hot-spot threshold $z$ = 3'), ('z5', 'Hot-spot threshold $z$ = 5')])]
# metrics of the ablation table that are computed against the setting's own reference (daggers of tables_rev.md)
OWN = {**{r: {'area_r', 'phase_bacc'} for r in ('r6', 'r15', 'r20')}, **{z: {'seed_P', 'area_r', 'phase_bacc'} for z in ('z3', 'z5')}}


# ----------------------------------------------------------------------------------------------------------------- style
import matplotlib._mathtext as _mt
_mt.SHRINK_FACTOR = 0.8                          # sub- and superscripts at 0.8 (default 0.7) of the base size
plt.rcParams.update({
    'font.family': 'sans-serif', 'font.sans-serif': ['Arial', 'Helvetica', 'Liberation Sans', 'DejaVu Sans'],
    'font.size': 7.2, 'axes.titlesize': 7.6, 'axes.labelsize': 7.2, 'xtick.labelsize': 6.8, 'ytick.labelsize': 6.8, 'legend.fontsize': 6.8,
    'axes.linewidth': 0.6, 'xtick.major.width': 0.6, 'ytick.major.width': 0.6, 'xtick.major.size': 2.2, 'ytick.major.size': 2.2,
    'xtick.major.pad': 2, 'ytick.major.pad': 2, 'axes.labelpad': 2.5,
    'axes.spines.top': False, 'axes.spines.right': False, 'axes.edgecolor': INK, 'xtick.color': INK, 'ytick.color': INK, 'text.color': INK,
    'lines.linewidth': 1.0, 'lines.markersize': 4, 'legend.frameon': False, 'legend.handlelength': 1.6, 'legend.handletextpad': 0.5,
    'legend.columnspacing': 1.2, 'legend.labelspacing': 0.3, 'pdf.fonttype': 42, 'ps.fonttype': 42, 'savefig.dpi': 300, 'figure.dpi': 100,
    'axes.unicode_minus': True, 'axes.titleweight': 'normal'})
_FONT = next((f for f in ['Arial', 'Helvetica', 'Liberation Sans', 'DejaVu Sans'] if f in {x.name for x in matplotlib.font_manager.fontManager.ttflist}), 'DejaVu Sans')
plt.rcParams.update({'mathtext.fontset': 'custom', 'mathtext.rm': _FONT, 'mathtext.it': f'{_FONT}:italic', 'mathtext.bf': f'{_FONT}:bold', 'mathtext.cal': _FONT, 'mathtext.default': 'regular'})


def mn(s):
    """typographic minus."""
    return s.replace('-', '−')


def sf(x, d=3):
    return mn(f'{x:+.{d}f}')


def ff(x, d=2):
    s = f'{x:.{d}f}'
    if float(s) == 0: s = s.lstrip('-')
    return mn(s)


class Canvas:
    """figure of fixed size in mm; axes are placed in mm from the top left corner."""

    def __init__(self, w, h):
        self.w, self.h = w, h
        self.fig = plt.figure(figsize=(w * MM, h * MM))

    def ax(self, x, y, w, h, **kw):
        return self.fig.add_axes([x / self.w, 1 - (y + h) / self.h, w / self.w, h / self.h], **kw)

    def text(self, x, y, s, **kw):
        kw = dict(dict(ha='left', va='top'), **kw)
        return self.fig.text(x / self.w, 1 - y / self.h, s, **kw)

    def letter(self, x, y, s):
        return self.text(x, y, f'({s})', fontsize=8.4, fontweight='bold')

    def legend(self, x, y, handles, labels, loc='upper left', **kw):
        kw = dict(dict(borderaxespad=0, fontsize=6.5), **kw)
        lg = self.fig.legend(handles, labels, loc=loc, bbox_to_anchor=(x / self.w, 1 - y / self.h), **kw)
        return lg

    def vline(self, x, y0, y1, **kw):
        kw = dict(dict(color='#BBBBBB', lw=0.6, ls=(0, (3, 2))), **kw)
        self.fig.add_artist(Line2D([x / self.w] * 2, [1 - y0 / self.h, 1 - y1 / self.h], transform=self.fig.transFigure, **kw))


def tidy(ax, grid='x'):
    ax.grid(axis=grid, color='#E3E3E3', lw=0.5, zorder=0); ax.set_axisbelow(True)


def spread_labels(y, gap, lo, hi):
    """push label positions apart (keeps order) so adjacent labels are >= gap apart"""
    y = np.array(y, float); order = np.argsort(y); out = y.copy()
    for _ in range(200):
        moved = False
        for a, b in zip(order[:-1], order[1:]):
            if out[b] - out[a] < gap - 1e-9:
                m = (out[a] + out[b]) / 2; out[a], out[b] = m - gap / 2, m + gap / 2; moved = True
        if not moved: break
    return np.clip(out, lo, hi)


def inside(vals, lim, what):
    """every value that is meant to be drawn on scale must be inside the axis limits."""
    v = np.asarray(vals, float).ravel()
    assert np.isfinite(v).all() and v.min() >= lim[0] - 1e-9 and v.max() <= lim[1] + 1e-9, f'{what}: {v.min():.4f}..{v.max():.4f} outside {lim}'


# ----------------------------------------------------------------------------------------------------------------- read back
def harvest(fig, name):
    """data of every artist tagged with a gid 'd:<figure>|...' (read back from the artist, not from the input variables)."""
    out = {}

    def rec(a):
        g = a.get_gid()
        if isinstance(g, str) and g.startswith('d:'):
            prefix, key = g[2:].split('|', 1)
            assert prefix == name, f'gid {g} in {name}'
            assert key not in out, f'duplicate gid {g}'
            if isinstance(a, Line2D):
                out[key] = dict(x=[float(v) for v in a.get_xdata(orig=True)], y=[float(v) for v in a.get_ydata(orig=True)],
                                marker=str(a.get_marker()), color=to_hex(a.get_color()), mec=to_hex(a.get_markeredgecolor()))
            elif isinstance(a, Text):
                out[key] = dict(text=a.get_text(), color=to_hex(a.get_color()))
            elif isinstance(a, PathCollection):
                out[key] = dict(offsets=np.asarray(a.get_offsets(), float).tolist())
            elif isinstance(a, AxesImage):
                out[key] = dict(array=np.ma.filled(a.get_array(), np.nan).astype(float).tolist())
            else:
                raise TypeError(f'cannot read back {type(a)} ({g})')
            ax = getattr(a, 'axes', None)
            if ax is not None and ax.name != 'polar':
                out[key]['xlabel'] = ax.get_xlabel()
                if isinstance(a, Line2D) and len(a.get_ydata()):       # name of the row (y tick label) the artist sits on
                    y0 = float(np.mean(np.asarray(a.get_ydata(), float)))
                    ticks = list(ax.get_yticks()); labs = [t.get_text() for t in ax.get_yticklabels()]
                    near = [(abs(t - y0), l) for t, l in zip(ticks, labs) if abs(t - y0) < 0.49]
                    out[key]['row'] = min(near)[1] if near else ''
        for c in a.get_children(): rec(c)
    rec(fig)
    return out


def check_text_overlap(fig, name):
    """report pairs of visible texts whose boxes overlap and texts that leave the canvas (a help for the visual check)."""
    fig.canvas.draw(); ren = fig.canvas.get_renderer()
    items = []
    for t in fig.findobj(Text):
        if not t.get_visible() or not t.get_text().strip(): continue
        bb = t.get_window_extent(ren)
        if bb.width <= 0 or bb.height <= 0: continue
        items.append((t.get_text().replace('\n', ' '), bb))
    W, H = fig.bbox.width, fig.bbox.height
    msgs = []
    for s, b in items:
        if b.x0 < -1 or b.y0 < -1 or b.x1 > W + 1 or b.y1 > H + 1: msgs.append(f'off canvas: {s!r} {b.x0:.0f},{b.y0:.0f},{b.x1:.0f},{b.y1:.0f} of {W:.0f}x{H:.0f}')
    for i in range(len(items)):
        for j in range(i + 1, len(items)):
            a, b = items[i][1], items[j][1]
            dx = min(a.x1, b.x1) - max(a.x0, b.x0); dy = min(a.y1, b.y1) - max(a.y0, b.y0)
            if dx > 1.0 and dy > 1.0: msgs.append(f'overlap: {items[i][0]!r} | {items[j][0]!r} ({dx:.0f}x{dy:.0f}px)')
    print(f'[{name}] text check: {len(msgs)} message(s)')
    for m in msgs[:60]: print('    ' + m)


PLOTTED = {}


def save(cv, out, name):
    check_text_overlap(cv.fig, name)
    PLOTTED[name] = harvest(cv.fig, name)
    cv.fig.savefig(out / f'{name}.pdf'); cv.fig.savefig(out / f'{name}.png', dpi=300); plt.close(cv.fig); print('wrote', name)


# ----------------------------------------------------------------------------------------------------------------- data
class Data:
    def __init__(self, root):
        self.root = Path(root); res = self.root / 'results'
        j = lambda p: json.loads((res / p).read_text())
        self.P = j('rev_eval/primary.json'); self.S = j('rev_eval/secondary.json')
        self.N = j('rev_eval_extra/numbers_rev.json'); self.I = j('rev_eval_extra/interventions.json')
        self.L = j('rev_eval_extra/levels.json'); self.R = j('rev_eval_extra/reference.json')
        for k, v in (('primary', self.P), ('secondary', self.S), ('numbers_rev', self.N), ('interventions', self.I)):
            assert not v.get('provisional'), f'{k} is provisional'
        self.cfg = load_config(None); self.meta = Meta(self.cfg['meta']); self.res = res

    def sec(self, split, label):
        return self.S['splits'][split][label]

    def delta(self, split, label, metric='R2_mean3'):
        """row - ours with its interval (secondary.json stores ours - row)."""
        d = self.sec(split, label)['ours_minus_this'][metric]
        return -d['delta'], [-d['ci95'][1], -d['ci95'][0]]

    def staged(self):
        g = self.R['groups']['分阶段流程，8 倍增强']           # staged pipeline, 8-fold augmentation
        d = self.N['data']['reference']['rows']['staged']['ours_minus_this']['R2_mean3']
        return dict(g=g, delta=-d['delta'], ci=[-d['ci95'][1], -d['ci95'][0]])


# ----------------------------------------------------------------------------------------------------------------- figure 1
def fig_models(D, out):
    F = 'fig_models'
    cv = Canvas(180, 173)
    prim = {s: D.P['splits'][s]['strongest_label'] for s in ('recipe', 'session')}

    # ---------------- (a) recipe split
    rows = sorted(BASELINES + [OURS, 'staged'], key=lambda k: -(D.staged()['g']['mean']['R2_mean3'] if k == 'staged' else D.sec('recipe', k)['mean']['R2_mean3']))
    n = len(rows)
    name_of = lambda k: 'Ours' if k == OURS else ('Staged U-Net → regressor' if k == 'staged' else k)
    cv.letter(0.5, 0.8, 'a'); cv.text(6.5, 1.0, 'Recipe-grouped five-fold CV (625 droplets)', fontsize=7.6)
    ax = cv.ax(30, 8.5, 31.5, 63.5); ad = cv.ax(64.5, 8.5, 22, 63.5, sharey=ax)
    tidy(ax); tidy(ad)
    xa, xd = (0.60, 0.81), (-0.175, 0.022)
    for i, k in enumerate(rows):
        y = n - 1 - i; ours = k == OURS
        if k == 'staged':
            st = D.staged(); mean = st['g']['mean']['R2_mean3']; seeds = st['g']['seeds']['R2_mean3']; col = C['staged']; mk = 's'; d, ci = st['delta'], st['ci']
        else:
            e = D.sec('recipe', k); mean = e['mean']['R2_mean3']; seeds = e['seeds']['R2_mean3']; col = C['full'] if ours else BCOL[k]; mk = 'o'
        if k == prim['recipe']:
            for a in (ax, ad): a.axhspan(y - 0.5, y + 0.5, color=C_BAND, lw=0, zorder=0)
        inside(seeds + [mean], xa, f'{F} a {k}')
        ax.plot(seeds, [y] * len(seeds), '|', ms=4.6, mew=0.7, color='#7F7F7F', zorder=2, gid=f'd:{F}|a|seeds|{k}')
        ax.plot([mean], [y], marker=mk, ls='', ms=4, mfc=col if ours else 'white', mec=col, mew=0.9, zorder=4, gid=f'd:{F}|a|mean|{k}')
        ens = 'Ours, 7-run ensemble' if ours else f'{k}, 7-run ensemble'
        if ens in D.S['splits']['recipe']:
            v = D.sec('recipe', ens)['mean']['R2_mean3']; inside([v], xa, f'{F} a ens {k}')
            ecol = C['ens'] if ours else col
            ax.plot([v], [y], marker='D', ls='', ms=3.8, mfc=ecol if ours else 'none', mec=ecol, mew=0.9, zorder=5, gid=f'd:{F}|a|ens|{k}')
        if ours:
            ad.text(-0.008, y, 'reference', ha='right', va='center', fontsize=6.5, color='#666666', bbox=dict(fc='white', ec='none', pad=0.5), zorder=5)
        else:
            if k != 'staged': d, ci = D.delta('recipe', k)
            inside([d] + ci, xd, f'{F} a delta {k}')
            dc = C_NEG if ci[1] < 0 else (C_POS if ci[0] > 0 else C_NS)
            ad.plot(ci, [y, y], color=dc, lw=1.1, solid_capstyle='butt', zorder=3, gid=f'd:{F}|a|ci|{k}')
            ad.plot([d], [y], 'o', ms=3.6, color=dc, mec='white', mew=0.4, zorder=4, gid=f'd:{F}|a|delta|{k}')
    ax.set_yticks(range(n)); ax.set_yticklabels([name_of(k) for k in rows[::-1]], fontsize=6.6)
    for lab, k in zip(ax.get_yticklabels(), rows[::-1]):
        if k == OURS: lab.set_fontweight('bold')
    ax.set_ylim(-0.6, n - 0.4); ax.set_xlim(*xa); ax.set_xticks([0.65, 0.70, 0.75, 0.80]); ax.tick_params(axis='y', length=0)
    ax.set_xlabel('R², mean of 3 salts', fontsize=7.0)
    ad.set_xlim(*xd); ad.set_xticks([-0.1, 0]); ad.set_xticks([-0.15, -0.05], minor=True); ad.set_xticklabels([mn('-0.1'), '0'], fontsize=6.5)
    ad.axvline(0, color=INK, lw=0.7, zorder=2); ad.tick_params(axis='y', length=0, labelleft=False); ad.spines['left'].set_visible(False)
    ad.set_xlabel('ΔR², model − ours\n(95% CI)', fontsize=6.7)

    # ---------------- (b) days held out
    base = sorted(BASELINES + [OURS], key=lambda k: -D.sec('session', k)['mean']['R2_mean3'])
    ctrl = sorted(CONTROLS, key=lambda k: -D.sec('session', k)['mean']['R2_mean3'])
    rows = base + ['hdr'] + ctrl
    n = len(rows)
    cv.letter(89.5, 0.8, 'b'); cv.text(95.5, 1.0, 'Whole imaging days held out (379 droplets)', fontsize=7.6)
    ax = cv.ax(119, 8.5, 34, 132); ad = cv.ax(156.5, 8.5, 22, 132, sharey=ax)
    tidy(ax); tidy(ad)
    xa, xd = (0.34, 0.85), (-0.215, 0.062)
    long = {'No global bypass, concept gradient cut': 'No global bypass,\nconcept gradient cut', 'Step losses off, init kept': 'No step losses',
            'Step losses off, no init': 'No step losses, no init', 'No EDS-pretrained init': 'No EDS init'}      # names of the ablation table
    same = D.S['same_droplets']['groups']
    for i, k in enumerate(rows):
        if k == 'hdr': continue
        y = n - 1 - i; ours = k == OURS
        e = D.sec('session', k); mean = e['mean']['R2_mean3']; seeds = e['seeds']['R2_mean3']
        col = C['full'] if ours else BCOL.get(k, '#555555')
        rcv = same[k]['recipe_cv']['R2_mean3']
        if k == prim['session']:
            for a in (ax, ad): a.axhspan(y - 0.5, y + 0.5, color=C_BAND, lw=0, zorder=0)
        off = mean < xa[0]
        on_seeds = [s for s in seeds if s >= xa[0]]
        inside(on_seeds + [rcv] + ([] if off else [mean]), xa, f'{F} b {k}')
        ax.plot(on_seeds, [y] * len(on_seeds), '|', ms=4.6, mew=0.7, color='#7F7F7F', zorder=2, gid=f'd:{F}|b|seeds|{k}')
        ax.plot([rcv], [y], marker='^', ls='', ms=3.8, mfc='white', mec='#8A8A8A', mew=0.8, zorder=3, gid=f'd:{F}|b|cv379|{k}')
        if off:
            ax.plot([xa[0] + 0.017], [y], marker='<', ls='', ms=4.4, mfc=col, mec=col, zorder=5, clip_on=False)
            ax.text(0.482, y, f'mean {ff(mean, 3)}', ha='left', va='center', fontsize=6.4, color=INK, zorder=6,
                    bbox=dict(fc='white', ec='none', pad=0.3), gid=f'd:{F}|b|offtext|{k}')
        else:
            ax.plot([mean, rcv], [y, y], color='#CFCFCF', lw=0.7, zorder=1)
            ax.plot([mean], [y], marker='o', ls='', ms=4, mfc=col if ours else 'white', mec=col, mew=0.9, zorder=4, gid=f'd:{F}|b|mean|{k}')
        if ours:
            ad.text(-0.008, y, 'reference', ha='right', va='center', fontsize=6.5, color='#666666', bbox=dict(fc='white', ec='none', pad=0.5), zorder=5)
        else:
            d, ci = D.delta('session', k)
            dc = C_NEG if ci[1] < 0 else (C_POS if ci[0] > 0 else C_NS)
            if d < xd[0]:
                assert ci[1] >= xd[0]
                ad.plot([xd[0] + 0.006, ci[1]], [y, y], color=dc, lw=1.1, solid_capstyle='butt', zorder=3, gid=f'd:{F}|b|offci|{k}')
                ad.plot([xd[0] + 0.006], [y], marker='<', ls='', ms=4.0, mfc=dc, mec=dc, zorder=5, clip_on=False)
                ad.text(ci[1] + 0.012, y, ff(d, 3), ha='left', va='center', fontsize=6.4, color=dc, zorder=6, bbox=dict(fc='white', ec='none', pad=0.3), gid=f'd:{F}|b|offdelta|{k}')
            else:
                inside([d] + ci, xd, f'{F} b delta {k}')
                ad.plot(ci, [y, y], color=dc, lw=1.1, solid_capstyle='butt', zorder=3, gid=f'd:{F}|b|ci|{k}')
                ad.plot([d], [y], 'o', ms=3.6, color=dc, mec='white', mew=0.4, zorder=4, gid=f'd:{F}|b|delta|{k}')
    ticks = [n - 1 - i for i in range(n)]
    labs = ['Variants of our model' if k == 'hdr' else long.get(k, name_of(k)) for k in rows]
    ax.set_yticks(ticks); ax.set_yticklabels(labs, fontsize=6.6)
    for lab, k in zip(ax.get_yticklabels(), rows):
        if k == OURS: lab.set_fontweight('bold')
        if k == 'hdr': lab.set_fontstyle('italic'); lab.set_color('#555555')
    yh = n - 1 - rows.index('hdr')
    for a in (ax, ad): a.axhline(yh, color='#BBBBBB', lw=0.6, zorder=1)
    ax.set_ylim(-0.6, n - 0.4); ax.set_xlim(*xa); ax.set_xticks([0.4, 0.5, 0.6, 0.7, 0.8]); ax.tick_params(axis='y', length=0)
    ax.set_xlabel('R², mean of 3 salts\n(pooled)', fontsize=7.0)
    ad.set_xlim(*xd); ad.set_xticks([-0.2, -0.1, 0]); ad.set_xticklabels([mn(s) for s in ['-0.2', '-0.1', '0']], fontsize=6.5)
    ad.axvline(0, color=INK, lw=0.7, zorder=2); ad.tick_params(axis='y', length=0, labelleft=False); ad.spines['left'].set_visible(False)
    ad.set_xlabel('ΔR², model − ours\n(95% CI)', fontsize=6.7)
    b4 = D.sec('session', 'EfficientNet-B4')['seeds']['R2_mean3']
    div = [s for s in b4 if s < 0]; rest = [s for s in b4 if s >= 0]
    assert len(div) == 1 and len(rest) == 4
    cv.text(103.0, 150.6, f'EfficientNet-B4: one of five seeds diverged (R² {ff(div[0])}, not drawn);\nthe other four give {min(rest):.2f}–{max(rest):.2f}.',
            fontsize=6.5, color='#333333', gid=f'd:{F}|b|b4note')

    # ---------------- (c) per salt, same 379 droplets under both protocols
    mods = [OURS, 'Swin-T', 'EfficientNetV2-S', 'ConvNeXt-T']
    cv.letter(0.5, 83.6, 'c'); cv.text(6.5, 83.8, 'Per salt, the same 379 droplets', fontsize=7.6)
    ax = cv.ax(30, 89.5, 56.5, 51.5)
    tidy(ax)
    H = len(mods) + 1.5; yt, yl = [], []
    xc = (0.30, 1.0)
    for j, s in enumerate(ORDER):
        base_y = (2 - j) * H - (0.55 if s == 'NaHCO3' else 0)
        head = SLAB[s] + (' (confounded with session and detector mode)' if s == 'NaHCO3' else '')
        ax.text(-0.40, base_y + len(mods) - 0.45, head, transform=ax.get_yaxis_transform(), ha='left', va='bottom', fontsize=6.8, fontweight='bold')
        for i, k in enumerate(mods):
            y = base_y + len(mods) - 1 - i; yt.append(y); yl.append(name_of(k))
            a = same[k]['recipe_cv'][f'R2_{s}']; b = same[k]['day_held_out'][f'R2_{s}']
            col = C['full'] if k == OURS else BCOL[k]
            inside([a, b], xc, f'{F} c {k} {s}')
            ax.plot([b, a], [y, y], color='#CCCCCC', lw=0.7, zorder=1)
            ax.plot([a], [y], 'o', ls='', ms=3.7, mfc=col, mec=col, mew=0.9, zorder=3, gid=f'd:{F}|c|cv|{k}|{s}')
            ax.plot([b], [y], 'o', ls='', ms=3.7, mfc='white', mec=col, mew=0.9, zorder=3, gid=f'd:{F}|c|day|{k}|{s}')
    ax.axhline(H - 0.72 - 0.0, color='#555555', lw=0.8, ls=(0, (3, 2)))
    ax.axhline(2 * H - 0.75, color='#E3E3E3', lw=0.5)
    ax.set_yticks(yt); ax.set_yticklabels(yl, fontsize=6.5); ax.tick_params(axis='y', length=0)
    for lab in ax.get_yticklabels():
        if lab.get_text() == 'Ours': lab.set_fontweight('bold')
    ax.set_ylim(-1.15, 2 * H + len(mods) + 0.65); ax.set_xlim(*xc); ax.set_xticks([0.4, 0.6, 0.8, 1.0]); ax.spines['left'].set_visible(False)
    ax.set_xlabel('R² per salt (pooled)', fontsize=7.0)
    hs = [Line2D([], [], marker='o', color='k', ls='', ms=3.7, mew=0.8), Line2D([], [], marker='o', color='k', ls='', ms=3.7, mew=0.8, mfc='white')]
    cv.legend(30, 149.2, hs, ['recipe-grouped CV', 'days held out'], ncol=2, handletextpad=0.2, columnspacing=1.0)

    # ---------------- shared legend of (a), (b)
    h = [Line2D([], [], marker='|', color='#7F7F7F', ls='', ms=5, mew=0.8),
         Line2D([], [], marker='o', color='k', ls='', ms=4, mfc='white', mew=0.9),
         Line2D([], [], marker='D', color=C['ens'], ls='', ms=3.8, mfc='none', mew=0.9),
         Line2D([], [], marker='^', color='#8A8A8A', ls='', ms=3.8, mfc='white', mew=0.8),
         Patch(fc=C_BAND, ec='none'),
         Line2D([], [], color=C_NEG, marker='o', ms=3.6, lw=1.1), Line2D([], [], color=C_NS, marker='o', ms=3.6, lw=1.1)]
    lab = ['one seed run', 'mean over seed runs (ours filled)', '(a) seven-run ensemble', '(b) recipe-grouped CV, same 379 droplets',
           'pre-specified primary comparison', '95% CI of Δ below 0', '95% CI of Δ includes 0']
    cv.legend(1.0, 158.5, h, lab, ncol=3, columnspacing=2.2, handletextpad=0.5, labelspacing=0.4, fontsize=6.7)
    save(cv, out, F)


# ----------------------------------------------------------------------------------------------------------------- figure 2
def fig_ablation(D, out):
    F = 'fig_ablation'
    steps = D.N['data']['steps']['metrics']
    rec = D.S['splits']['recipe']
    label_of = {}
    for lab, e in rec.items():
        r0 = e['runs'][0]
        if r0.startswith('abl_'): label_of[r0[4:].rsplit('_s', 1)[0]] = lab
    full = D.sec('recipe', OURS)
    rows = [('full', 'Full model')]
    for g, items in ABL:
        rows.append(('hdr', g)); rows += items
    ny = len(rows); Y = [ny - 1 - i for i in range(ny)]
    band, start = [], None
    for i, (k, _) in enumerate(rows + [('hdr', '')]):
        if k == 'hdr':
            if start is not None: band.append((start, i - 1))
            start = i
    cv = Canvas(180, 177)
    top, hh = 10.8, 143.0

    def shade(ax):
        for b, (a0, a1) in enumerate(band):
            if b % 2 == 0: ax.axhspan(Y[a1] - 0.5, Y[a0] + 0.5, color='#F1F3F6', lw=0, zorder=0)

    # (a) delta R2
    ax = cv.ax(44.5, top, 33.5, hh); tidy(ax); shade(ax); ax.axvline(0, color=INK, lw=0.7, zorder=2)
    xa = (-0.166, 0.036)
    for i, (k, nm) in enumerate(rows):
        y = Y[i]
        if k == 'hdr': continue
        if k == 'full':
            ax.text(0, y, 'reference', ha='right', va='center', fontsize=6.5, color='#666666', bbox=dict(fc='white', ec='none', pad=0.5), zorder=5); continue
        lab = label_of[k]; d, ci = D.delta('recipe', lab)
        sd = [s - full['mean']['R2_mean3'] for s in D.sec('recipe', lab)['seeds']['R2_mean3']]
        col = C_NEG if ci[1] < 0 else (C_POS if ci[0] > 0 else C_NS)
        inside(sd + [d] + ci, xa, f'{F} a {k}')
        ax.plot(sd, [y] * len(sd), ls='', marker='o', ms=2.9, mfc='white', mec=col, mew=0.6, zorder=3, gid=f'd:{F}|a|seeds|{k}')
        ax.plot(ci, [y, y], color=col, lw=1.3, solid_capstyle='butt', zorder=4, gid=f'd:{F}|a|ci|{k}')
        ax.plot([d], [y], 'o', ms=4.4, color=col, mec='white', mew=0.4, zorder=5, gid=f'd:{F}|a|delta|{k}')
        ax.text(1.025, y, sf(d), transform=ax.get_yaxis_transform(), ha='left', va='center', fontsize=6.5,
                color=col if col != C_NS else INK, fontweight='bold' if col != C_NS else 'normal', gid=f'd:{F}|a|value|{k}')
    ax.set_yticks(Y); ax.set_yticklabels([n for _, n in rows], fontsize=6.6); ax.tick_params(axis='y', length=0)
    for (k, _), t in zip(rows, ax.get_yticklabels()):
        if k == 'full': t.set_fontweight('bold')
        if k == 'hdr': t.set_fontstyle('italic'); t.set_color('#555555')
    ax.set_ylim(-0.6, ny - 0.4); ax.set_xlim(*xa); ax.set_xticks([-0.15, -0.10, -0.05, 0]); ax.set_xticklabels([mn(s) for s in ['-.15', '-.10', '-.05', '0']], fontsize=6.4)
    ax.set_xlabel('ΔR² vs full model\n(95% CI)', fontsize=6.8)
    cv.letter(0.5, 1.0, 'a'); cv.text(61.2, 3.8, 'Concentration R²\n(mean of 3 salts)', ha='center', fontsize=6.8, linespacing=1.05)
    # (b) step metrics
    mets = [('drop_iou', 'Droplet\nIoU', [0.4, 0.8], None), ('r_s4', 'Map $r$\n($\\sigma$ = 4)', [-0.4, 0, 0.8], None),
            ('seed_P', 'Seed\nprecision', [0.6, 0.8], None), ('area_r', 'Region\narea $r$', [0, 0.5], None),
            ('phase_bacc', 'Phase\nbal. acc.', [0.4, 0.6, 0.8], None)]
    x0, w, gap = 88.0, 11.9, 1.7
    cv.letter(84.0, 1.0, 'b')
    for j, (m, title, ticks, _) in enumerate(mets):
        ax = cv.ax(x0 + j * (w + gap), top, w, hh); tidy(ax); shade(ax)
        ref = [r[m] for r in steps['full']['per_run']]
        ax.axvspan(min(ref), max(ref), color=C['full'], alpha=0.16, lw=0, zorder=0)
        ax.plot([steps['full']['mean'][m]] * 2, [-0.6, ny - 0.4], color=C['full'], lw=0.6, zorder=1, gid=f'd:{F}|b|refline|{m}')
        allv = [r[m] for k, _ in rows if k != 'hdr' for r in steps[k]['per_run'] if r[m] is not None]
        lo, hi = min(allv), max(allv); pad = 0.09 * (hi - lo)
        xl = (lo - pad, hi + pad)
        for i, (k, _) in enumerate(rows):
            if k == 'hdr': continue
            y = Y[i]; v = [r[m] for r in steps[k]['per_run'] if r[m] is not None]
            if not v:
                ax.text(0.5, y, 'n/a', transform=ax.get_yaxis_transform(), ha='center', va='center', fontsize=6.5, color='#7A7A7A', gid=f'd:{F}|b|na|{m}|{k}'); continue
            inside(v, xl, f'{F} b {m} {k}')
            if m in OWN.get(k, ()):
                st = dict(marker='s', ms=2.9, mfc='white', mec='#8A8A8A', mew=0.7)
            elif k == 'full':
                st = dict(marker='o', ms=3.0, mfc=C['full'], mec=C['full'], mew=0.6)
            else:
                st = dict(marker='o', ms=3.0, mfc='white', mec=INK, mew=0.6)
            ax.plot(v, [y] * len(v), ls='', zorder=3, gid=f'd:{F}|b|{m}|{k}', **st)
        ax.set_xlim(*xl); ax.set_xticks([t for t in ticks if xl[0] <= t <= xl[1]]); ax.set_xticklabels([mn(f'{t:g}'.replace('0.', '.')) for t in ax.get_xticks()], fontsize=6.4)
        ax.set_ylim(-0.6, ny - 0.4); ax.set_yticks([]); ax.spines['left'].set_visible(False)
        cv.text(x0 + j * (w + gap) + w / 2, 3.8, title, ha='center', fontsize=6.6, linespacing=1.05)
    # (c) per-salt heat map
    M = np.full((ny, 3), np.nan)
    for i, (k, _) in enumerate(rows):
        if k == 'hdr': continue
        M[i] = 0.0 if k == 'full' else [D.delta('recipe', label_of[k], f'R2_{s}')[0] for s in ORDER]
    vmax = float(np.nanmax(np.abs(M)))
    cmap = matplotlib.colormaps['RdBu'].copy(); cmap.set_bad('white')
    norm = TwoSlopeNorm(0, -vmax, vmax)
    for part, cols, x, w in (('CaMg', [0, 1], 154.8, 15.2), ('Na', [2], 170.9, 8.0)):
        ax = cv.ax(x, top, w, hh)
        sub = np.ma.masked_invalid(M[:, cols])
        im = ax.imshow(sub, cmap=cmap, norm=norm, aspect='auto', extent=(-0.5, len(cols) - 0.5, -0.5, ny - 0.5), origin='upper', interpolation='none')
        im.set_gid(f'd:{F}|c|image|{part}')
        for i, (k, _) in enumerate(rows):
            if k == 'hdr': continue
            for jj, c in enumerate(cols):
                v = M[i, c]
                shown = '0' if k == 'full' else ('0.00' if round(float(v), 2) == 0 else mn(f'{v:+.2f}'))
                ax.text(jj, ny - 1 - i, shown, ha='center', va='center', fontsize=6.4,
                        color='white' if abs(v) > 0.6 * vmax else INK, gid=f'd:{F}|c|value|{k}|{ORDER[c]}')
        ax.set_xticks(range(len(cols))); ax.set_xticklabels(['NaHCO$_3^{*}$' if ORDER[c] == 'NaHCO3' else SLAB[ORDER[c]] for c in cols], fontsize=6.4)
        ax.set_yticks([]); ax.tick_params(length=0); ax.spines[:].set_visible(False); ax.set_ylim(-0.6, ny - 0.4)
    cv.letter(153.4, 1.0, 'c'); cv.text(167.6, 3.8, 'ΔR² per salt\n(vs full model)', ha='center', fontsize=6.8, linespacing=1.05)
    cax = cv.ax(156.4, top + hh + 6.4, 21.0, 1.9)
    cb = cv.fig.colorbar(im, cax=cax, orientation='horizontal'); cb.ax.tick_params(labelsize=6.4, length=2); cb.outline.set_linewidth(0.4)
    cb.set_ticks([-0.1, 0, 0.1]); cb.set_ticklabels([mn('-0.1'), '0', '0.1'])
    # legend
    h = [Line2D([], [], color=C_NEG, marker='o', ms=4.2, lw=1.2), Line2D([], [], color=C_NS, marker='o', ms=4.2, lw=1.2),
         Line2D([], [], marker='o', ls='', ms=2.9, mfc='white', mec=INK, mew=0.6),
         Patch(fc=C['full'], alpha=0.25, ec='none'),
         Line2D([], [], marker='s', ls='', ms=2.9, mfc='white', mec='#8A8A8A', mew=0.7)]
    lab = ['95% CI of Δ below 0', '95% CI of Δ includes 0', 'one seed run', 'full model: seed range (band) and mean (line)',
           '$\\dagger$ scored against that setting’s own reference']
    cv.legend(1.0, 163.6, h, lab, ncol=2, columnspacing=2.0, handletextpad=0.5, labelspacing=0.35, fontsize=6.6)
    cv.text(124.0, 165.6, '* NaHCO$_3$: level confounded with\nimaging session and detector mode', fontsize=6.6, linespacing=1.15)
    save(cv, out, F)


# ----------------------------------------------------------------------------------------------------------------- figure 3
def fig_predictions(D, out):
    F = 'fig_predictions'
    runs = D.sec('recipe', 'Ours, 7-run ensemble')['runs']
    split = Split('recipe', D.cfg['splits']['recipe'], D.meta)
    g = load_group('ens', D.res / 'cv5', runs, split, 'test', D.meta).ensemble()
    Ps = np.concatenate([p[0, :, :3] for p in g.P]); Ys = np.concatenate([y[:, :3] for y in g.Y])
    assert len(Ys) == 625
    e = D.sec('recipe', 'Ours, 7-run ensemble')['mean']
    lev = D.L['splits']['recipe']['objects']
    cv = Canvas(180, 70)
    xs = {'CaCl2': 8.5, 'MgSO4': 48.5, 'NaHCO3': 94.0}; letters = dict(CaCl2='a', MgSO4='b', NaHCO3='c')
    rng = np.random.default_rng(0)
    for s in ORDER:
        j = SIDX[s]; lv = np.array(LEVELS[s])
        ax = cv.ax(xs[s], 9.0, 34.0, 51.0); tidy(ax, 'both')
        masks = [np.isclose(Ys[:, j], l) for l in lv]
        assert sum(m.sum() for m in masks) == len(Ys)
        data = [Ps[m, j] for m in masks]
        vp = ax.violinplot(data, positions=lv, widths=0.2, showextrema=False, showmedians=False, points=100)
        for b in vp['bodies']: b.set_facecolor(C_SALT[s]); b.set_edgecolor('none'); b.set_alpha(0.28)
        inside(Ps[:, j], (0, 2.6), f'{F} {s}')
        sc = ax.scatter(Ys[:, j] + rng.uniform(-0.045, 0.045, len(Ys)), Ps[:, j], s=2.5, color=C_SALT[s], alpha=0.25, lw=0, zorder=2)
        sc.set_gid(f'd:{F}|{letters[s]}|points|{s}')
        mu = np.array([d.mean() for d in data]); sd = np.array([d.std() for d in data])      # SD with ddof 0, as sd_pred of levels.json
        for l, m_, s_ in zip(lv, mu, sd):
            ax.plot([l, l], [m_ - s_, m_ + s_], color=INK, lw=0.8, zorder=4, marker='_', ms=3.6, mew=0.8, gid=f'd:{F}|{letters[s]}|sd|{s}|{l:g}')
        ax.plot(lv, mu, 'o', ls='', ms=3.2, color=INK, zorder=5, gid=f'd:{F}|{letters[s]}|mean|{s}')
        ax.plot([0, 2.5], [0, 2.5], ls=(0, (3, 2)), color=GREY, lw=0.8, zorder=1)
        ax.set_xlim(0, 2.3); ax.set_ylim(0, 2.6); ax.set_yticks([0, 0.5, 1, 1.5, 2, 2.5]); ax.set_xticks(lv); ax.set_xticklabels([f'{l:g}'.lstrip('0') if l < 1 else f'{l:g}' for l in lv], fontsize=6.5)
        ax.set_xlabel(f'Design {SLAB[s]} (mM)', fontsize=7.0)
        ax.text(0.04, 0.975, f'R² = {e["R2_" + s]:.2f}\nMAE = {e["MAE_" + s]:.2f} mM', transform=ax.transAxes, va='top', ha='left', fontsize=6.8,
                gid=f'd:{F}|{letters[s]}|text|{s}')
        if s == 'CaCl2': ax.set_ylabel('Predicted (mM)', fontsize=7.0)
        cv.letter(xs[s] - (7.6 if s == 'CaCl2' else 5.0), 1.0, letters[s])
        cv.text(xs[s] + 17.0, 1.0, SLAB[s], ha='center', fontsize=7.8)
        if s == 'NaHCO3': cv.text(xs[s] + 17.0, 4.8, 'confounded with session and detector mode', ha='center', fontsize=6.4, color='#444444')
    cv.vline(86.2, 1.0, 66.0, color='#777777')
    # (d) bias and MAE per design level, ensemble and single model (levels.json, pooled over the 625 droplets)
    ax1 = cv.ax(143.4, 9.0, 35.2, 23.5); ax2 = cv.ax(143.4, 36.5, 35.2, 23.5, sharex=ax1)
    tidy(ax1, 'y'); tidy(ax2, 'y'); ax1.axhline(0, color=INK, lw=0.6)
    for s in ORDER:
        j = SIDX[s]; lv = np.array(LEVELS[s]); masks = [np.isclose(Ys[:, j], l) for l in lv]
        bias = [float((Ps[m, j] - Ys[m, j]).mean()) for m in masks]; mae = [float(np.abs(Ps[m, j] - Ys[m, j]).mean()) for m in masks]
        sb = [lev['ours']['levels'][s][f'{l:g}']['bias'] for l in lv]; sm = [lev['ours']['levels'][s][f'{l:g}']['MAE'] for l in lv]
        eb_ = [lev['ours_ens']['levels'][s][f'{l:g}']['bias'] for l in lv]; em_ = [lev['ours_ens']['levels'][s][f'{l:g}']['MAE'] for l in lv]
        assert np.allclose(bias, eb_, atol=1e-6) and np.allclose(mae, em_, atol=1e-6), 'ensemble levels differ from levels.json'
        for ax, ens_v, one_v, q in ((ax1, bias, sb, 'bias'), (ax2, mae, sm, 'mae')):
            ax.plot(lv, one_v, ls=(0, (2.5, 1.6)), marker='o', color=C_SALT[s], ms=2.6, mfc='white', mew=0.7, lw=0.8, zorder=2, gid=f'd:{F}|d|{q}|single|{s}')
            ax.plot(lv, ens_v, '-o', color=C_SALT[s], ms=3, mec='white', mew=0.4, lw=1.1, zorder=3, gid=f'd:{F}|d|{q}|ens|{s}')
        inside(bias + sb, (-0.6, 0.35), f'{F} d bias {s}'); inside(mae + sm, (0, 0.6), f'{F} d mae {s}')
    ax1.set_ylabel('Bias (mM)', fontsize=7.0); ax2.set_ylabel('MAE (mM)', fontsize=7.0); ax2.set_xlabel('Design level (mM)', fontsize=7.0); ax1.tick_params(labelbottom=False)
    ax1.set_xticks([0.5, 1, 1.5, 2]); ax2.set_xticklabels(['0.5', '1', '1.5', '2'], fontsize=6.5); ax2.set_xticks([0.25, 0.75], minor=True)
    ax1.set_ylim(-0.6, 0.35); ax2.set_ylim(0, 0.6); ax1.tick_params(axis='y', labelsize=6.5); ax2.tick_params(axis='y', labelsize=6.5)
    h = [Line2D([], [], color=C_SALT[s], lw=1.4) for s in ORDER]
    ax2.legend(h, [SLAB[s] for s in ORDER], loc='upper left', ncol=1, handlelength=1.0, borderaxespad=0.1, labelspacing=0.1, fontsize=6.4)
    h = [Line2D([], [], color=INK, lw=1.1, marker='o', ms=3), Line2D([], [], color=INK, lw=0.8, ls=(0, (2.5, 1.6)), marker='o', ms=2.6, mfc='white', mew=0.7)]
    cv.legend(178.8, 0.6, h, ['7-run ensemble', 'single model'], loc='upper right', ncol=1, handletextpad=0.35, handlelength=1.9, labelspacing=0.2, fontsize=6.4)
    cv.letter(134.8, 1.0, 'd')
    save(cv, out, F)


# ----------------------------------------------------------------------------------------------------------------- figure 4
def load_identity(D, run):
    got = {k: [] for k in ('ids', 'frac', 'prof_pred', 'prof_ref')}
    split = Split('recipe', D.cfg['splits']['recipe'], D.meta)
    for f in range(5):
        d = D.res / 'rev_extra' / run / f'fold{f}'
        done = json.loads((d / 'done.json').read_text())
        assert done['part'] == 'test' and done['whole_fold'] and done['repro']['passed'], f'{d}: not a reproduced test output'
        with np.load(d / 'identity.npz') as z:
            ids = [str(i) for i in z['sample_ids']]
            assert ids == split.folds[f]['test']
            got['ids'] += ids
            for k, key in (('frac', 'phase_frac'), ('prof_pred', 'prof_pred'), ('prof_ref', 'prof_ref')):
                got[k].append(z[key].astype(np.float64))
    return got['ids'], {k: np.concatenate(got[k]) for k in ('frac', 'prof_pred', 'prof_ref')}


def fig_analysis(D, out):
    F = 'fig_analysis'
    runs = D.N['data']['identity']['runs']
    assert runs == [f'main_recipe_s{i}' for i in range(5)]
    per = [load_identity(D, r) for r in runs]
    ids = per[0][0]; assert all(p[0] == ids for p in per) and len(ids) == 625
    st = D.N['data']['identity']['mean_over_seeds']
    Ys = D.meta.salts(ids)
    cv = Canvas(180, 180)
    # ---------------- (a) radial profiles: quartiles over droplets per seed, then mean over seeds
    rc = (np.arange(10) + 0.5) / 10
    cv.letter(0.5, 0.8, 'a'); cv.text(6.5, 1.0, 'Radial profiles of the seven element maps', fontsize=7.8)
    x0, w, gap = 11.0, 21.2, 3.0
    prof_axes = []
    norm = lambda p: p / np.maximum(p.mean(1, keepdims=True), 1e-6)
    for i, el in enumerate(ELEMENTS):
        ax = cv.ax(x0 + i * (w + gap), 10.6, w, 28.0, sharey=prof_axes[0] if prof_axes else None); prof_axes.append(ax); tidy(ax, 'y')
        for key, col, bcol, alpha, nm in (('prof_ref', '#555555', GREY, 0.30, 'ref'), ('prof_pred', C['full'], C['full'], 0.18, 'pred')):
            q = np.mean([np.percentile(norm(p[1][key][:, i]), [25, 50, 75], 0) for p in per], 0)        # (3, 10)
            ax.fill_between(rc, q[0], q[2], color=bcol, alpha=alpha, lw=0)
            ax.plot(rc, q[0], color=col, lw=0.0, gid=f'd:{F}|a|{nm}|q25|{el}')
            ax.plot(rc, q[1], color=col, lw=1.3, gid=f'd:{F}|a|{nm}|q50|{el}')
            ax.plot(rc, q[2], color=col, lw=0.0, gid=f'd:{F}|a|{nm}|q75|{el}')
        r = st['radial_median_r'][el]
        ax.set_title(f'{el}   $r$ = {r:.2f}', pad=2, fontsize=7.2)
        ax.title.set_gid(f'd:{F}|a|title|{el}')
        ax.set_xlim(0, 1); ax.set_xticks([0, 0.5, 1]); ax.set_xticklabels(['0', '0.5', '1'], fontsize=7.0)
        ax.tick_params(axis='y', labelsize=7.0)
        if i: ax.tick_params(labelleft=False)
    prof_axes[0].set_ylim(bottom=0)
    prof_axes[0].set_ylabel('Relative intensity', fontsize=7.1)
    cv.text(94.5, 43.1, 'Normalised radius (0 = droplet centre, 1 = equivalent radius)', ha='center', fontsize=7.1)
    cv.legend(178.8, 1.0, [Line2D([], [], color=C['full'], lw=1.4), Line2D([], [], color='#555555', lw=1.4), Patch(fc=GREY, alpha=0.35, ec='none')],
              ['predicted map', 'EDS-derived reference map', 'interquartile range'], loc='upper right', ncol=3, columnspacing=1.0, fontsize=7.0)
    # ---------------- (b) phase area share against design level
    cv.letter(0.5, 49.4, 'b'); cv.text(6.5, 49.6, 'Predicted phase area share by design level', fontsize=7.8)
    xs = {'CaCl2': 11.0, 'MgSO4': 69.8, 'NaHCO3': 130.8}
    fr = np.stack([100 * p[1]['frac'] for p in per])                                 # (S, N, 3)
    for s in ORDER:
        j = SIDX[s]; lv = np.array(LEVELS[s]); ax = cv.ax(xs[s], 60.5, 48.0, 32.0); tidy(ax, 'y')
        sel = [np.isclose(Ys[:, j], l) for l in lv]
        ends, labs, top_all = [], [], 0.0
        for k in range(3):
            m = np.array([fr[:, q, k].mean() for q in sel])
            se = np.array([np.mean(fr[:, q, k].std(1, ddof=1)) / np.sqrt(q.sum()) for q in sel])
            rho = st['phase_salt_spearman'][PH[k]][s]
            ax.plot(lv, m, '-o', color=C_PHASE[k], ms=2.8, mec='white', mew=0.4, lw=1.1, zorder=3, gid=f'd:{F}|b|mean|{s}|{PH[k]}')
            for l, m_, e_ in zip(lv, m, se):
                ax.plot([l, l], [m_ - e_, m_ + e_], color=C_PHASE[k], lw=0.7, marker='_', ms=3.2, mew=0.7, zorder=2, gid=f'd:{F}|b|se|{s}|{PH[k]}|{l:g}')
            ends.append(m[-1]); labs.append(f'{PH[k]}\nρ = {sf(rho, 2)}'); top_all = max(top_all, float((m + se).max()))
        top = 1.10 * top_all; ax.set_ylim(0, top)
        for k, ly in enumerate(spread_labels(ends, 0.20 * top, 0.09 * top, 0.93 * top)):
            ax.text(2.09, ly, labs[k], color=C_PHASE_TXT[k], fontsize=7.0, va='center', ha='left', linespacing=1.05, gid=f'd:{F}|b|label|{s}|{PH[k]}')
        ax.set_xlabel(f'Design {SLAB[s]} (mM)', fontsize=7.1); ax.set_xticks(lv)
        ax.set_xticklabels([f'{l:g}'.lstrip('0') if l < 1 else f'{l:g}' for l in lv], fontsize=7.0); ax.set_xlim(0.1, 2.88); ax.spines['bottom'].set_bounds(0.1, 2.05)
        ax.xaxis.set_label_coords((1.07 - 0.1) / 2.78, -0.13)                       # centred under the levels, not under the labels
        ax.tick_params(axis='y', labelsize=7.0)
        if s == 'CaCl2': ax.set_ylabel('Area share of droplet (%)', fontsize=7.1)
        if s == 'NaHCO3': cv.text(xs[s] + 22.0, 52.9, 'confounded with imaging session\nand detector mode', ha='center', fontsize=7.0, color='#444444', linespacing=1.1)
    cv.vline(124.8, 53.0, 101.0, color='#777777')
    # ---------------- (c) share of the full-swap transfer carried by the two pathways
    cv.letter(0.5, 103.0, 'c'); cv.text(6.5, 103.2, 'Donor swap: share of full-swap transfer', fontsize=7.8)
    ax = cv.ax(27.0, 111.5, 56.0, 36.5); tidy(ax)
    rows = [('CaMg', 'CaCl$_2$ + MgSO$_4$\n(indicator G)', 3.55), ('CaCl2', 'CaCl$_2$', 2.45), ('MgSO4', 'MgSO$_4$', 1.45),
            ('NaHCO3', 'NaHCO$_3$*', 0.0)]
    for split_name, key, mfc_open, off in (('recipe', 'main_recipe', False, (0.30, 0.10)), ('session', 'main_session', True, (-0.10, -0.30))):
        lk = D.I['swap'][key]['leakage']
        for path, share, col, mk, dy in (('concept', 'concept_share', C_CONC, 'o', off[0]), ('bypass', 'bypass_share', C_BYP, 's', off[1])):
            for s, _, y in rows:
                v = lk[share][s]['value']; ci = lk[share][s]['ci95']
                inside([v] + ci, (0, 1.0), f'{F} c {split_name} {path} {s}')
                ax.plot(ci, [y + dy] * 2, color=col, lw=0.9, solid_capstyle='butt', zorder=3, gid=f'd:{F}|c|ci|{split_name}|{path}|{s}')
                ax.plot([v], [y + dy], marker=mk, ls='', ms=3.3 if mk == 'o' else 3.0, mfc='white' if mfc_open else col, mec=col, mew=0.8, zorder=4,
                        gid=f'd:{F}|c|share|{split_name}|{path}|{s}')
    ax.axhline(0.72, color='#555555', lw=0.8, ls=(0, (3, 2)))
    ax.axvline(0.5, color='#BBBBBB', lw=0.6, zorder=1)
    ax.set_yticks([r[2] for r in rows]); ax.set_yticklabels([r[1] for r in rows], fontsize=7.0); ax.tick_params(axis='y', length=0)
    ax.set_ylim(-0.55, 4.1); ax.set_xlim(0, 1.0); ax.set_xticks([0, 0.25, 0.5, 0.75, 1.0]); ax.set_xticklabels(['0', '0.25', '0.5', '0.75', '1'], fontsize=7.0)
    ax.spines['left'].set_visible(False); ax.set_xlabel('Share of full-swap transfer (95% CI)', fontsize=7.1)
    h = [Line2D([], [], color=C_CONC, marker='o', ls='', ms=3.3), Line2D([], [], color=C_BYP, marker='s', ls='', ms=3.0),
         Line2D([], [], color=INK, marker='o', ls='', ms=3.3), Line2D([], [], color=INK, marker='o', mfc='white', ls='', ms=3.3)]
    cv.legend(27.0, 156.6, h, ['concept path', 'global bypass', 'recipe-grouped CV', 'days held out'], ncol=2, columnspacing=1.2, handletextpad=0.2, labelspacing=0.25, fontsize=7.0)
    g_r = D.I['swap']['main_recipe']['leakage']['G_CaMg']; g_s = D.I['swap']['main_session']['leakage']['G_CaMg']
    gtxt = lambda g: f'{ff(g["value"], 3)} [{ff(g["ci95"][0], 3)}, {ff(g["ci95"][1], 3)}]'
    cv.text(1.0, 166.0, f'G = concept share − bypass share (CaCl$_2$ + MgSO$_4$):\nrecipe-grouped CV {gtxt(g_r)} (main indicator);\ndays held out {gtxt(g_s)}.',
            fontsize=7.0, gid=f'd:{F}|c|G', linespacing=1.2)
    # ---------------- (d) reference minus same-form control
    cv.letter(89.5, 103.0, 'd'); cv.text(95.5, 103.2, 'Node interventions: reference − same-form control', fontsize=7.8)
    con = {(c['a'], c['b']): c['difference'] for c in D.I['node']['main_recipe']['contrast_reference_minus_control']}
    nodes = [('D', 'Droplet mask', ('D_ref', 'D_ctl')), ('S', 'Crystal seeds', ('S_ref', 'S_ctl')), ('A', 'Crystal regions', ('A_ref', 'A_ctl')),
             ('P', 'Region phases', ('P_ref', 'P_ctl')), ('R', 'Ring statistics$^\\ddagger$', ('R_ref', 'orig')),
             ('M', 'Element maps (all 7)', ('M_ref', 'M_ctl')), ('MMgS', 'Mg and S maps only', ('M_refMgS', 'M_ctlMgS')),
             ('ALL', 'All nodes together', ('REF_ALL', 'CTL_ALL'))]
    n = len(nodes)
    ax = cv.ax(120.0, 112.5, 28.0, 38.5); az = cv.ax(152.5, 112.5, 24.4, 38.5, sharey=ax)
    tidy(ax); tidy(az)
    xf, xz = (-0.46, 0.05), (-0.0105, 0.0105)
    ax.axvspan(xz[0], xz[1], color='#E8E8E8', lw=0, zorder=0)
    for i, (key, lab, pair) in enumerate(nodes):
        y = n - 1 - i; dca = con[pair]['R2_CaMg']; dna = con[pair]['R2_NaHCO3']
        col = lambda d: C_NEG if d['ci95'][1] < 0 else (C_POS if d['ci95'][0] > 0 else C_NS)
        for panel_, a, lim in (('full', ax, xf), ('zoom', az, xz)):
            for q, d, dy, st in (('CaMg', dca, 0.23, dict(marker='o', ms=3.5, mfc=col(dca), mec=col(dca))),
                                 ('NaHCO3', dna, -0.30, dict(marker='D', ms=2.7, mfc='white', mec='#8A8A8A'))):
                lc = col(dca) if q == 'CaMg' else '#8A8A8A'
                vals = [d['delta']] + d['ci95']
                if min(vals) >= lim[0] and max(vals) <= lim[1]:
                    a.plot(d['ci95'], [y + dy] * 2, color=lc, lw=1.0, solid_capstyle='butt', zorder=3, gid=f'd:{F}|d|{panel_}|ci|{q}|{key}')
                    a.plot([d['delta']], [y + dy], ls='', mew=0.7, zorder=4, gid=f'd:{F}|d|{panel_}|delta|{q}|{key}', **st)
                else:
                    assert panel_ == 'zoom' and max(vals) < lim[0], f'{F} d {key} {q} off scale on {panel_}: {vals}'
                    a.plot([lim[0] + 0.0007], [y + dy], marker='<', ls='', ms=3.2, mfc=st['mfc'], mec=st['mec'], mew=0.7, zorder=4, clip_on=False)
                    a.text(lim[0] + 0.0024, y + dy, 'off scale', fontsize=7.0, color=lc, va='center', ha='left', gid=f'd:{F}|d|{panel_}|off|{q}|{key}')
    for a in (ax, az):
        a.axvline(0, color=INK, lw=0.7, zorder=2); a.axhline(2.5, color='#BBBBBB', lw=0.6)
    ax.set_yticks(range(n)); ax.set_yticklabels([nd[1] for nd in nodes[::-1]], fontsize=7.0); ax.tick_params(axis='y', length=0)
    az.tick_params(axis='y', length=0, labelleft=False); az.spines['left'].set_visible(False)
    ax.set_ylim(-0.6, n - 0.4); ax.set_xlim(*xf); ax.set_xticks([-0.4, -0.2, 0]); ax.set_xticklabels([mn('-0.4'), mn('-0.2'), '0'], fontsize=7.0)
    az.set_xlim(*xz); az.set_xticks([-0.01, 0, 0.01]); az.set_xticklabels([mn('-0.01'), '0', '0.01'], fontsize=7.0)
    cv.text(134.0, 108.5, 'full range', ha='center', fontsize=7.0); cv.text(164.7, 108.5, 'shaded range, enlarged', ha='center', fontsize=7.0)
    cv.text(149.0, 155.3, 'ΔR², reference − control (95% CI)', ha='center', fontsize=7.1)
    h = [Line2D([], [], color=C_NEG, marker='o', ms=3.5, lw=1.0), Line2D([], [], color=C_NS, marker='o', ms=3.5, lw=1.0),
         Line2D([], [], color=C_POS, marker='o', ms=3.5, lw=1.0), Line2D([], [], color='#8A8A8A', marker='D', mfc='white', ms=2.7, lw=1.0)]
    cv.legend(92.0, 159.6, h, ['CaCl$_2$ + MgSO$_4$: CI below 0', 'CaCl$_2$ + MgSO$_4$: CI includes 0', 'CaCl$_2$ + MgSO$_4$: CI above 0', 'NaHCO$_3$* (shown apart)'],
              ncol=2, columnspacing=1.0, handletextpad=0.4, labelspacing=0.25, fontsize=7.0)
    cv.text(92.0, 168.6, '* confounded with imaging session and detector mode.\n$^\\ddagger$ control is the unmodified prediction.\nReferences: EDS-derived targets and the training droplet mask.', fontsize=7.0, linespacing=1.18)
    save(cv, out, F)


# ----------------------------------------------------------------------------------------------------------------- figure 5: radars
ABL_C = {'noinit': '#CC3311', 'conconly_init': '#332288', 'conconly': '#EE6677', 'nomap': '#228833', 'nocrystal': '#CCBB44', 'fixeddisk': '#AA3377', 'cellpose': '#8C8C8C'}
RADAR_ABL = ['noinit', 'conconly_init', 'conconly', 'nomap', 'nocrystal', 'fixeddisk', 'cellpose']      # panel (c), as in the first submission


def radar(cv, ax, names, series, ranges, gid, highlight=(), fontsize=5.8):
    """series: list of (key, values, style); values in original units; ranges per axis (larger = better); values below an
    axis range are drawn at the centre."""
    m = len(names); ang = np.linspace(0, 2 * np.pi, m, endpoint=False)
    ax.set_theta_offset(np.pi / 2); ax.set_theta_direction(-1); ax.set_ylim(0, 1.0); ax.set_yticks([0.25, 0.5, 0.75, 1.0]); ax.set_yticklabels([])
    ax.grid(color='#DDDDDD', lw=0.5); ax.spines['polar'].set_visible(False); ax.set_xticks(ang); ax.set_xticklabels([])
    for i, (a, n, (lo, hi)) in enumerate(zip(ang, names, ranges)):
        sx, cy = np.sin(a), np.cos(a)
        ha = 'center' if abs(sx) < 0.15 else ('left' if sx > 0 else 'right'); va = 'bottom' if cy > 0.15 else ('top' if cy < -0.15 else 'center')
        rng = f'{ff(lo)} to {ff(hi)}'; top = va == 'bottom' and ha == 'center'; bot = va == 'top'
        if top:
            ax.annotate(n, (a, 1.07), xytext=(0, 7), textcoords='offset points', ha=ha, va='bottom', fontsize=fontsize, annotation_clip=False)
            ax.annotate(rng, (a, 1.07), xytext=(0, 0), textcoords='offset points', ha=ha, va='bottom', fontsize=4.8, color='#666666', annotation_clip=False, gid=f'd:{gid}|range|{i}')
        else:
            dy = 3.2 if not bot else 0
            ax.annotate(n, (a, 1.07), xytext=(0, dy), textcoords='offset points', ha=ha, va='center' if not bot else 'top', fontsize=fontsize, annotation_clip=False)
            ax.annotate(rng, (a, 1.07), xytext=(0, dy - 7.3 if not bot else -8.4), textcoords='offset points', ha=ha, va='center' if not bot else 'top',
                        fontsize=4.8, color='#666666', annotation_clip=False, gid=f'd:{gid}|range|{i}')
    for key, vals, st in series:
        v = np.array([max((x - lo) / (hi - lo), 0.0) if x is not None and np.isfinite(x) else np.nan for x, (lo, hi) in zip(vals, ranges)])
        vv = np.r_[v, v[0]]; aa = np.r_[ang, ang[0]]
        ax.plot(aa, vv, gid=f'd:{gid}|line|{key}', **st)
        if np.isnan(v).any():                                    # mark the missing axes' neighbours so that isolated values stay visible
            ok = ~np.isnan(v)
            ax.plot(ang[ok], v[ok], ls='', marker='o', ms=2.2, color=st['color'], zorder=st.get('zorder', 3))
        if key in highlight: ax.fill(aa[~np.isnan(vv)], vv[~np.isnan(vv)], color=st['color'], alpha=0.08, lw=0)


def axis_ranges(M, margin=0.05):
    out = []
    for j in range(M.shape[1]):
        c = M[:, j][np.isfinite(M[:, j])]; lo, hi = c.min(), c.max(); pad = max(margin * (hi - lo), 0.005)
        out.append((lo - pad, min(hi + pad, 1.0)))          # every metric of the radars is bounded by 1
    return out


def fig_radar(D, out):
    F = 'fig_radar'
    span = {s: max(LEVELS[s]) - min(LEVELS[s]) for s in SK}
    names6 = ['R² NaHCO$_3$*', 'R² CaCl$_2$', 'R² MgSO$_4$', 'Hardness acc.', '1 − norm. MAE', 'Seed-ens. R²']

    def six(split, k):
        if k == 'staged':
            row = D.N['data']['reference']['rows']['staged']; m = row['mean']; hard = row['hardness']['accuracy']
            ens = D.N['macros']['RseqEnsThree']['value']
        else:
            e = D.sec(split, k); m = e['mean']; hard = D.N['data'][split]['groups'][k]['hardness']['accuracy']; ens = e['seed_ensemble']['R2_mean3']
        nmae = np.mean([m[f'MAE_{s}'] / span[s] for s in SK])
        return [m['R2_NaHCO3'], m['R2_CaCl2'], m['R2_MgSO4'], hard, 1 - nmae, ens]

    SHOWN = [OURS, 'staged', 'ConvNeXt-T', 'EfficientNetV2-S', 'Swin-T', 'DINOv2 ViT-S/14']
    B4 = 'EfficientNet-B4'

    def style(k, split):
        if k == OURS: return dict(color=C['full'], lw=1.6, zorder=6)
        if k == B4 and split == 'session': return dict(color='#333333', lw=0.8, ls=(0, (1, 1.4)), zorder=5)
        if k not in SHOWN: return dict(color='#C4C4C4', lw=0.55, zorder=2)
        return dict(color=C['staged'] if k == 'staged' else BCOL[k], lw=0.9, ls=(0, (3, 1.5)) if k == 'staged' else '-', zorder=4)

    cv = Canvas(180, 80)
    axes = []
    for x in (14.0, 74.0, 134.0):
        axes.append(cv.ax(x, 17.0, 32.0, 32.0, projection='polar'))
    for ax, split, letter, x in [(axes[0], 'recipe', 'a', 0.5), (axes[1], 'session', 'b', 60.5)]:
        keys = [OURS] + BASELINES + (['staged'] if split == 'recipe' else [])
        M = np.array([six(split, k) for k in keys])
        scale_rows = [i for i, k in enumerate(keys) if not (split == 'session' and k == B4)]
        R = axis_ranges(M[scale_rows])
        if split == 'recipe': assert min(M[:, j].min() - R[j][0] for j in range(6)) >= -1e-12
        order = sorted(range(len(keys)), key=lambda i: (keys[i] in SHOWN) + (keys[i] == B4))
        radar(cv, ax, names6, [(keys[i], M[i], style(keys[i], split)) for i in order], R, f'{F}|{letter}', highlight=[OURS])
        cv.letter(x, 1.0, letter)
        cv.text(x + 30.0, 2.0, 'Baselines, recipe-grouped CV' if split == 'recipe' else 'Baselines, imaging days held out', ha='center', fontsize=7)
    mk = [('drop_iou', 'Droplet IoU'), ('r_s4', 'Map $r$'), ('seed_P', 'Seed precision'), ('area_r', 'Region area $r$'), ('phase_bacc', 'Phase bal. acc.'), ('R2', 'Conc. R²')]
    names = {k: n for _, items in ABL for k, n in items}
    rows = ['full'] + RADAR_ABL
    steps = D.N['data']['steps']['metrics']
    rec = D.S['splits']['recipe']
    label_of = {e['runs'][0][4:].rsplit('_s', 1)[0]: lab for lab, e in rec.items() if e['runs'][0].startswith('abl_')}
    label_of['full'] = OURS

    def val(k, m):
        if m == 'R2': return D.sec('recipe', label_of[k])['mean']['R2_mean3']
        v = steps[k]['mean'].get(m)
        return np.nan if v is None else v
    M = np.array([[val(k, m) for m, _ in mk] for k in rows], float); R = axis_ranges(M)
    series = []
    for k, vals in zip(rows, M):
        st = dict(color=C['full'], lw=1.6, zorder=6) if k == 'full' else dict(color=ABL_C[k], lw=0.85, zorder=3)
        series.append((k, vals, st))
    radar(cv, axes[2], [n for _, n in mk], series, R, f'{F}|c', highlight=['full'])
    cv.letter(120.5, 1.0, 'c'); cv.text(150.0, 2.0, 'Ablations, every step (recipe-grouped CV)', ha='center', fontsize=7)
    # legends
    h = [Line2D([], [], **style(k, 'recipe')) for k in SHOWN] + [Line2D([], [], **style('other', 'recipe')), Line2D([], [], **style(B4, 'session'))]
    lab = ['Ours', 'Staged U-Net → regressor (a)', 'ConvNeXt-T', 'EfficientNetV2-S', 'Swin-T', 'DINOv2 ViT-S/14',
           'Other SEM-only baselines (6 in a, 6 in b)', 'EfficientNet-B4 in (b), partly below range']
    shown_b = [k for k in SHOWN if k != 'staged']
    n_a = len([k for k in BASELINES if k not in SHOWN]); n_b = len([k for k in BASELINES if k not in SHOWN and k != B4])
    lab[6] = f'Other SEM-only baselines ({n_a} in a, {n_b} in b)'
    cv.legend(2.0, 57.0, h, lab, ncol=2, columnspacing=1.0, labelspacing=0.35, handlelength=1.8)
    h = [Line2D([], [], color=C['full'], lw=1.6)] + [Line2D([], [], color=ABL_C[k], lw=0.85) for k in RADAR_ABL]
    cv.legend(121.0, 57.0, h, ['Full model (reference)'] + [names[k] for k in RADAR_ABL], ncol=2, columnspacing=0.8, labelspacing=0.35, handlelength=1.6)
    cv.text(2.0, 73.2, '* NaHCO$_3$: level confounded with imaging session and detector mode. Each axis spans only the models drawn in its panel (range under the axis name),\n'
            'so small differences look large; farther from the centre is better.', fontsize=5.6, color='#444444', linespacing=1.2)
    save(cv, out, F)


# ----------------------------------------------------------------------------------------------------------------- main
def main():
    ap = argparse.ArgumentParser(); ap.add_argument('--out'); ap.add_argument('--only', nargs='*')
    a = ap.parse_args()
    D = Data(ROOT)
    out = Path(a.out) if a.out else ROOT.parent / 'manuscript_rev/figures'
    out.mkdir(parents=True, exist_ok=True)
    figs = dict(models=fig_models, ablation=fig_ablation, predictions=fig_predictions, analysis=fig_analysis, radar=fig_radar)
    for name, fn in figs.items():
        if a.only and name not in a.only: continue
        fn(D, out)
    nf = out / 'figures_results_plotted.json'      # merge, so that --only keeps the values of the other figures
    old = json.loads(nf.read_text()) if nf.exists() else {}
    nf.write_text(json.dumps({**old, **PLOTTED}, indent=1))


if __name__ == '__main__':
    main()
