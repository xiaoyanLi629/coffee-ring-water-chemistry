#!/usr/bin/env python
"""Automatic check of the five result figures of the revision.

Reads figures_results_plotted.json (values read back from the drawn matplotlib artists by make_figures_rev_results.py)
and compares every one of them with sources that it loads itself:
  - results/rev_eval/{secondary,primary}.json, results/rev_eval/secondary.md
  - results/rev_eval_extra/tables_rev.md, numbers_rev.json, interventions.{json,md}, levels.json, levels_by_level.csv, reference.json
  - and, independently of all summaries, the per-run files: pred_test.npz, metrics.json, identity.npz
No code of the plotting script or of scripts/rev is imported. Read only; writes figures_results_check.{txt,json}.
usage (cwd = revision/work):  python scripts/rev_figs/check_figures_rev_results_figfix.py [--fig_dir DIR]
_figfix copy: also checks the phase names and phase colours of fig_analysis(b) against the image figures.
_legib copy: the only changes are the expected row label of the combined row of fig_analysis(c) ("(indicator G)" instead
of "(pre-specified)") and the names of the two scripts in the checksum list.
"""
import os
import argparse
import ast
import csv
import hashlib
import json
import math
import re
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np
from scipy.stats import spearmanr

sys.dont_write_bytecode = True
ROOT = Path(__file__).resolve().parents[2]
RES = ROOT / 'results'
ap = argparse.ArgumentParser(); ap.add_argument('--fig_dir'); A = ap.parse_args()
FIG = Path(A.fig_dir) if A.fig_dir else ROOT.parent / 'manuscript_rev/figures'

jl = lambda p: json.loads((RES / p).read_text())
S = jl('rev_eval/secondary.json'); P = jl('rev_eval/primary.json'); N = jl('rev_eval_extra/numbers_rev.json')
I = jl('rev_eval_extra/interventions.json'); L = jl('rev_eval_extra/levels.json'); R = jl('rev_eval_extra/reference.json')
H = json.loads((FIG / 'figures_results_plotted.json').read_text())

SK = ['NaHCO3', 'CaCl2', 'MgSO4']
ELEMENTS = ['C', 'Ca', 'Cl', 'Mg', 'Na', 'O', 'S']
LEVELS = {'NaHCO3': [0.25, 0.5, 0.75, 1.0, 2.0], 'CaCl2': [0.5, 0.75, 1.0, 1.5, 2.0], 'MgSO4': [0.25, 0.5, 0.75, 1.0, 2.0]}
OURS = 'Ours (single model)'
STAGED_KEY = '分阶段流程，8 倍增强'

# ------------------------------------------------------------------------------------------------ bookkeeping
LOG = []                    # (figure, source, key, drawn, reference, tolerance, ok)
USED = set()


def num(s):
    s = s.replace('$-$', '-').replace('−', '-').replace('\\%', '').replace('%', '').replace('†', '').replace('\\dagger', '').replace('*', '').strip()
    return float(s)


def decimals(s):
    s = s.replace('$-$', '-').replace('†', '').strip()
    m = re.search(r'\.(\d+)', s)
    return len(m.group(1)) if m else 0


def chk(fig, source, key, drawn, ref, tol=1e-9):
    d, r = np.asarray(drawn, float), np.asarray(ref, float)
    ok = d.shape == r.shape and bool(np.all(np.abs(d - r) <= tol))
    diff = float(np.max(np.abs(d - r))) if d.shape == r.shape and d.size else float('nan')
    LOG.append((fig, source, key, d.tolist(), r.tolist(), tol, ok, diff))


def chk_tab(fig, source, key, drawn, cell):
    """drawn value(s) against one printed table cell, within half a unit of its last digit."""
    chk(fig, source, key, drawn, num(cell), 0.5 * 10 ** -decimals(cell) + 1e-9)


def chk_ci_tab(fig, source, key, delta, ci, cell):
    m = re.match(r'\s*([+\-]?[\d.]+)\s*\[\s*([+\-]?[\d.]+),\s*([+\-]?[\d.]+)\s*\]', cell.replace('$-$', '-'))
    assert m, cell
    chk(fig, source, key, [delta] + list(ci), [float(g) for g in m.groups()], 0.0005 + 1e-9)


def chk_str(fig, source, key, drawn, ref):
    LOG.append((fig, source, key, drawn, ref, 0, drawn == ref, 0.0 if drawn == ref else float('nan')))


def get(fig, key):
    USED.add((fig, key)); return H[fig][key]


def mn(s): return s.replace('-', '−')


# ------------------------------------------------------------------------------------------------ markdown tables
def md_sections(path):
    """{heading line: [table dicts]} of a markdown file (all heading levels)."""
    out, head, header = defaultdict(list), None, None
    lines = (RES / path).read_text().splitlines()
    for ln in lines:
        if ln.startswith('#'):
            head = ln.lstrip('#').strip(); header = None; continue
        if ln.startswith('|'):
            cells = [c.strip().replace('\\|', '|') for c in re.split(r'(?<!\\)\|', ln.strip().strip('|'))]
            if header is None: header = cells; continue
            if set(''.join(cells)) <= set('-: '): continue
            out[head].append(dict(zip(header, cells)))
        else:
            header = None
    return out


TAB = md_sections('rev_eval_extra/tables_rev.md')
SMD = md_sections('rev_eval/secondary.md')
IMD = md_sections('rev_eval_extra/interventions.md')
TR = {r['model'].split(': ', 1)[1].replace(' $\\to$ ', ' → '): r for r in TAB['recipe split']}
TS = {r['model'].split(': ', 1)[1]: r for r in TAB['session split']}
ABL_TAB = {r['setting'].replace('\\textbf{', '').replace('}', '').replace('†', '').strip(): r for r in TAB['Ablations (recipe split)']}


# ------------------------------------------------------------------------------------------------ independent recomputation from the runs
def salts(y):
    y = np.asarray(y, float)
    return np.stack([(y[:, 0] + y[:, 4]) / 2, (y[:, 1] + (y[:, 2] - 0.5) / 2) / 2, (y[:, 6] + y[:, 3] - 0.25) / 2], 1)


_C = {}


def run_pred(run, results='cv5', fname='pred_test.npz'):
    """-> per fold (ids, salt predictions, salt targets), droplets sorted by id."""
    k = (run, results, fname)
    if k not in _C:
        out = []
        for f in range(5):
            with np.load(RES / results / run / f'fold{f}' / fname) as z:
                ids = np.array([str(i) for i in z['sample_ids']]); o = np.argsort(ids)
                p = z['pred_point'] if 'pred_point' in z.files else z['pred']
                out.append((ids[o], salts(p[o]), salts(z['target'][o])))
        _C[k] = out
    return _C[k]


def r2(p, y): return 1 - ((p - y) ** 2).sum(0) / ((y - y.mean(0)) ** 2).sum(0)


def mae(p, y): return np.abs(p - y).mean(0)


def score(run, mode, keep=None, **kw):
    """(R2 per salt, MAE per salt) of one run; mode 'fold' or 'pooled'; keep: set of droplet ids (pooled)."""
    d = run_pred(run, **kw)
    if mode == 'fold': return np.mean([r2(p, y) for _, p, y in d], 0), np.mean([mae(p, y) for _, p, y in d], 0)
    ids = np.concatenate([a for a, _, _ in d]); p = np.concatenate([b for _, b, _ in d]); y = np.concatenate([c for _, _, c in d])
    if keep is not None:
        m = np.isin(ids, list(keep)); p, y = p[m], y[m]; assert m.sum() == len(keep)
    return r2(p, y), mae(p, y)


SESSION_IDS = set(np.concatenate([a for a, _, _ in run_pred('main_session_s0')]))
assert len(SESSION_IDS) == 379
METRICS = {'drop_iou': lambda m: m['drop_iou'], 'r_s4': lambda m: m['img_r']['s4'], 'seed_P': lambda m: m.get('seed_precision'),
           'area_r': lambda m: (m.get('region_comp_r') or {}).get('area_r'), 'phase_bacc': lambda m: m.get('phase_bacc')}


def run_metric(run, key):
    v = [METRICS[key](json.loads((RES / 'cv5' / run / f'fold{f}' / 'metrics.json').read_text())) for f in range(5)]
    v = [x for x in v if x is not None and math.isfinite(x)]       # folds without the quantity hold null or NaN
    return float(np.mean(v)) if v else None


def runs_of(split, label): return S['splits'][split][label]['runs']


# ------------------------------------------------------------------------------------------------ fig_models
def check_models():
    F = 'fig_models'
    G = lambda k: get(F, k)
    prim = {s: P['splits'][s]['strongest_label'] for s in ('recipe', 'session')}
    chk_str(F, 'primary.json', 'primary comparator, recipe split (highlighted row)', 'Swin-T', prim['recipe'])
    chk_str(F, 'primary.json', 'primary comparator, session split (highlighted row)', 'EfficientNetV2-S', prim['session'])
    for key in [k for k in H[F] if k.startswith('a|mean|')]:
        k = key.split('|')[2]
        if k == 'staged':
            g = R['groups'][STAGED_KEY]; mean = g['mean']['R2_mean3']; seeds = g['seeds']['R2_mean3']; tab = TR['Staged U-Net → regressor']
            re_seeds = [score(r, 'fold', results='cv5_tta', fname='pred_test_tta.npz')[0].mean() for r in g['runs']]
            src = 'reference.json'
        else:
            e = S['splits']['recipe'][k]; mean = e['mean']['R2_mean3']; seeds = e['seeds']['R2_mean3']
            tab = TR['Ours, single model' if k == OURS else k]
            re_seeds = [score(r, 'fold')[0].mean() for r in e['runs']]; src = 'secondary.json'
        m = G(key); s = G(f'a|seeds|{k}')
        chk(F, src, f'a mean {k}', m['x'], [mean]); chk_tab(F, 'tables_rev.md', f'a mean {k}', m['x'][0], tab['R2 3 salts'])
        chk(F, src, f'a seeds {k}', s['x'], seeds); chk(F, 'pred_test.npz', f'a seeds {k}', s['x'], re_seeds, 1e-6)
        chk(F, 'pred_test.npz', f'a mean {k}', m['x'], [np.mean(re_seeds)], 1e-6)
        chk(F, 'layout', f'a seeds row {k}', s['y'], [m['y'][0]] * len(s['y']))
        if k != OURS:
            d = G(f'a|delta|{k}'); c = G(f'a|ci|{k}')
            if k == 'staged':
                o = N['data']['reference']['rows']['staged']['ours_minus_this']['R2_mean3']
            else:
                o = S['splits']['recipe'][k]['ours_minus_this']['R2_mean3']
            chk(F, 'secondary.json' if k != 'staged' else 'numbers_rev.json', f'a delta {k}', d['x'], [-o['delta']])
            chk(F, 'secondary.json' if k != 'staged' else 'numbers_rev.json', f'a ci {k}', c['x'], [-o['ci95'][1], -o['ci95'][0]])
            chk_ci_tab(F, 'tables_rev.md', f'a delta+ci {k}', d['x'][0], c['x'], tab['Δ R2 3 salts, row − ours [95% CI]'])
            if k == prim['recipe']:
                p = P['splits']['recipe']['primary']
                chk(F, 'primary.json', 'a primary comparison', [d['x'][0]] + c['x'], [-p['delta'], -p['ci95'][1], -p['ci95'][0]])
        if f'a|ens|{k}' in H[F]:
            el = 'Ours, 7-run ensemble' if k == OURS else f'{k}, 7-run ensemble'
            x = G(f'a|ens|{k}')['x']
            chk(F, 'secondary.json', f'a ensemble {k}', x, [S['splits']['recipe'][el]['mean']['R2_mean3']]); chk_tab(F, 'tables_rev.md', f'a ensemble {k}', x[0], TR[el]['R2 3 salts'])
            runs = runs_of('recipe', el)
            ens = [(np.mean([run_pred(r)[f][1] for r in runs], 0), run_pred(runs[0])[f][2]) for f in range(5)]
            chk(F, 'pred_test.npz', f'a ensemble {k}', x, [np.mean([r2(p, y) for p, y in ens], 0).mean()], 1e-6)
    same_md = {r['model']: r for r in SMD['Same 379 droplets: recipe-grouped CV / imaging days held out (pooled)']}
    for key in [k for k in H[F] if k.startswith('b|seeds|')]:
        k = key.split('|')[2]; e = S['splits']['session'][k]
        tab = TS['Ours, single model' if k == OURS else k]
        mean = e['mean']['R2_mean3']; seeds = e['seeds']['R2_mean3']
        s = G(key); on = [v for v in seeds if v >= 0.34]
        chk(F, 'secondary.json', f'b seeds {k}', s['x'], on)
        re_seeds = [score(r, 'pooled')[0].mean() for r in e['runs']]
        chk(F, 'pred_test.npz', f'b seeds {k}', s['x'], [v for v in re_seeds if v >= 0.34], 1e-6)
        c379 = G(f'b|cv379|{k}')['x']
        chk(F, 'secondary.json', f'b cv379 {k}', c379, [S['same_droplets']['groups'][k]['recipe_cv']['R2_mean3']])
        rec_runs = runs_of('recipe', k)
        chk(F, 'pred_test.npz', f'b cv379 {k}', c379, [np.mean([score(r, 'pooled', keep=SESSION_IDS)[0].mean() for r in rec_runs])], 1e-6)
        if f'b|mean|{k}' in H[F]:
            m = G(f'b|mean|{k}')['x']
            chk(F, 'secondary.json', f'b mean {k}', m, [mean]); chk_tab(F, 'tables_rev.md', f'b mean {k}', m[0], tab['R2 3 salts'])
            chk(F, 'pred_test.npz', f'b mean {k}', m, [np.mean(re_seeds)], 1e-6)
        else:
            t = G(f'b|offtext|{k}')['text']
            chk_str(F, 'secondary.json', f'b off-scale mean text {k}', t, mn(f'mean {mean:.3f}'))
            chk_tab(F, 'tables_rev.md', f'b off-scale mean {k}', num(t.replace('mean', '')), tab['R2 3 salts'])
            chk(F, 'pred_test.npz', f'b off-scale mean {k}', [num(t.replace('mean', ''))], [np.mean(re_seeds)], 0.0005 + 1e-6)
        if k != OURS:
            o = e['ours_minus_this']['R2_mean3']; cell = tab['Δ R2 3 salts, row − ours [95% CI]']
            if f'b|delta|{k}' in H[F]:
                d = G(f'b|delta|{k}')['x']; c = G(f'b|ci|{k}')['x']
                chk(F, 'secondary.json', f'b delta {k}', d, [-o['delta']]); chk(F, 'secondary.json', f'b ci {k}', c, [-o['ci95'][1], -o['ci95'][0]])
                chk_ci_tab(F, 'tables_rev.md', f'b delta+ci {k}', d[0], c, cell)
            else:
                t = G(f'b|offdelta|{k}')['text']
                chk_str(F, 'secondary.json', f'b off-scale delta text {k}', t, mn(f'{-o["delta"]:.3f}'))
                chk(F, 'tables_rev.md', f'b off-scale delta {k}', [num(t)], [num(cell.split('[')[0])], 0.0005 + 1e-9)
                seg = G(f'b|offci|{k}')                              # clipped interval: right end on scale, left end at the axis edge
                chk(F, 'secondary.json', f'b off-scale interval, upper end {k}', [seg['x'][1]], [-o['ci95'][0]])
                chk(F, 'layout', f'b off-scale interval {k}: lower end lies left of the axis ticks and the true value is further left', [int(-o['ci95'][1] < seg['x'][0] < -0.2)], [1])
                chk_str(F, 'layout', f'b off-scale interval {k}: verdict colour', seg['color'], VERDICT([-o['ci95'][1], -o['ci95'][0]]))
                chk(F, 'layout', f'b off-scale interval {k}: row', [seg['y'][0]], [H[F][f'b|seeds|{k}']['y'][0]])
            if k == prim['session']:
                p = P['splits']['session']['primary']
                chk(F, 'primary.json', 'b primary comparison', [H[F][f'b|delta|{k}']['x'][0]] + H[F][f'b|ci|{k}']['x'], [-p['delta'], -p['ci95'][1], -p['ci95'][0]])
    b4 = S['splits']['session']['EfficientNet-B4']['seeds']['R2_mean3']
    note = G('b|b4note')['text']
    want = (f'EfficientNet-B4: one of five seeds diverged (R² {mn(f"{min(b4):.2f}")}, not drawn);\n'
            f'the other four give {sorted(b4)[1]:.2f}–{max(b4):.2f}.')
    chk_str(F, 'secondary.json', 'b EfficientNet-B4 footnote', note, want)
    chk(F, 'secondary.json', 'b EfficientNet-B4 diverged seeds (count)', [sum(v < 0 for v in b4)], [1])
    for key in [k for k in H[F] if k.startswith('c|')]:
        _, kind, k, s = key.split('|')
        x = G(key)['x']
        prot = 'recipe_cv' if kind == 'cv' else 'day_held_out'
        chk(F, 'secondary.json', f'c {kind} {k} {s}', x, [S['same_droplets']['groups'][k][prot][f'R2_{s}']])
        cell = same_md[k][f'R2 {s}'].split('/')[0 if kind == 'cv' else 1].strip()
        chk_tab(F, 'secondary.md', f'c {kind} {k} {s}', x[0], cell)
        runs = runs_of('recipe' if kind == 'cv' else 'session', k)
        chk(F, 'pred_test.npz', f'c {kind} {k} {s}', x, [np.mean([score(r, 'pooled', keep=SESSION_IDS)[0][SK.index(s)] for r in runs])], 1e-6)


# ------------------------------------------------------------------------------------------------ fig_ablation
ABL_NAME = {'noinit': 'No EDS init', 'conconly_init': 'No step losses', 'conconly': 'No step losses, no init', 'nomap_init': 'No map loss', 'nomap': 'No map loss, no init',
            'nosem': 'No SEM branch', 'nostats': 'No ring statistics', 'noconcept': 'No concept CNN', 'meanpool': 'Mean pooling', 'noglobal': 'No global bypass',
            'noglobal_detach': 'No global bypass, concept gradient cut', 'nocrystal': 'No crystal branch', 'fixeddisk': 'Fixed disks', 'iters1': 'One growth round',
            'cellpose': 'Cellpose seeds', 'noradial': 'No radial prior', 'r6': 'Window radius 6', 'r15': 'Window radius 15', 'r20': 'Window radius 20',
            'z3': 'Hot-spot threshold z=3', 'z5': 'Hot-spot threshold z=5', 'full': 'Full model'}
MET_COL = {'drop_iou': 'drop IoU', 'r_s4': 'map r', 'seed_P': 'seed P', 'area_r': 'area r', 'phase_bacc': 'phase bacc'}


def abl_label(cid):
    if cid == 'full': return OURS
    hits = [lab for lab, e in S['splits']['recipe'].items() if re.fullmatch(f'abl_{cid}_s\\d+', e['runs'][0])]
    assert len(hits) == 1, (cid, hits)
    return hits[0]


def check_ablation():
    F = 'fig_ablation'
    G = lambda k: get(F, k)
    chk(F, 'tables_rev.md', 'number of ablation settings drawn (a)', [len([k for k in H[F] if k.startswith('a|delta|')])], [len(ABL_TAB) - 1])
    full = S['splits']['recipe'][OURS]
    ysrow = {}
    FULL_Y = H[F]['b|drop_iou|full']['y'][0]
    for cid, name in ABL_NAME.items():
        tab = ABL_TAB[name]; lab = abl_label(cid); e = S['splits']['recipe'][lab]
        if cid != 'full':
            d = G(f'a|delta|{cid}'); c = G(f'a|ci|{cid}'); s = G(f'a|seeds|{cid}'); v = G(f'a|value|{cid}')['text']
            ysrow[cid] = d['y'][0]
            o = e['ours_minus_this']['R2_mean3']
            chk(F, 'secondary.json', f'a delta {cid}', d['x'], [-o['delta']]); chk(F, 'secondary.json', f'a ci {cid}', c['x'], [-o['ci95'][1], -o['ci95'][0]])
            chk_ci_tab(F, 'tables_rev.md', f'a delta+ci {cid}', d['x'][0], c['x'], tab['Δ 3 salts [95% CI]'])
            chk(F, 'secondary.json', f'a seeds {cid}', s['x'], [x - full['mean']['R2_mean3'] for x in e['seeds']['R2_mean3']])
            re_full = np.mean([score(r, 'fold')[0].mean() for r in full['runs']])
            chk(F, 'pred_test.npz', f'a seeds {cid}', s['x'], [score(r, 'fold')[0].mean() - re_full for r in e['runs']], 1e-6)
            chk(F, 'pred_test.npz', f'a delta {cid}', d['x'], [np.mean([score(r, 'fold')[0].mean() for r in e['runs']]) - re_full], 1e-6)
            chk_str(F, 'secondary.json', f'a printed value {cid}', v, mn(f'{-o["delta"]:+.3f}'))
            # printed value against the table: the table gives row - full with the same three digits
            chk(F, 'tables_rev.md', f'a printed value {cid}', [num(v)], [num(tab['Δ 3 salts [95% CI]'].split('[')[0])], 0.0005 + 1e-9)
        for m, col in MET_COL.items():
            cell = tab[col]
            runs = e['runs']
            vals = [run_metric(r, m) for r in runs]
            if f'b|na|{m}|{cid}' in H[F]:
                chk_str(F, 'tables_rev.md', f'b n/a {m} {cid}', (G(f'b|na|{m}|{cid}')['text'], cell), ('n/a', '--'))
                chk_str(F, 'metrics.json', f'b n/a {m} {cid}', all(x is None for x in vals), True)
                continue
            x = G(f'b|{m}|{cid}')['x']
            chk(F, 'metrics.json', f'b {m} {cid}', x, vals, 1e-9)
            chk(F, 'numbers_rev.json', f'b {m} {cid}', x, [p[m] for p in N['data']['steps']['metrics'][cid]['per_run']], 1e-12)
            chk_tab(F, 'tables_rev.md', f'b mean of seeds {m} {cid}', float(np.mean(x)), cell)
            chk_str(F, 'tables_rev.md', f'b dagger (square marker) {m} {cid}', H[F][f'b|{m}|{cid}']['marker'] == 's', '†' in cell)
            chk(F, 'layout', f'b {m} {cid} on the row of its setting', [H[F][f'b|{m}|{cid}']['y'][0]], [ysrow.get(cid, FULL_Y)])
    for m in MET_COL:
        x = G(f'b|refline|{m}')['x']
        chk(F, 'numbers_rev.json', f'b full-model mean line {m}', x, [N['data']['steps']['metrics']['full']['mean'][m]] * 2)
        chk_tab(F, 'tables_rev.md', f'b full-model mean line {m}', x[0], ABL_TAB['Full model'][MET_COL[m]])
    # heat map
    img_c = np.array(G('c|image|CaMg')['array'], float); img_n = np.array(G('c|image|Na')['array'], float)
    img = np.concatenate([img_c, img_n], 1)                      # columns CaCl2, MgSO4, NaHCO3
    ny = img.shape[0]
    per_salt_md = {r['model']: r for r in SMD['Per-salt differences (recipe)']}
    for cid, name in ABL_NAME.items():
        lab = abl_label(cid)
        row = ny - 1 - (ysrow[cid] if cid in ysrow else ny - 1)
        row = int(round(row))
        for j, s in enumerate(['CaCl2', 'MgSO4', 'NaHCO3']):
            t = G(f'c|value|{cid}|{s}')['text']
            if cid == 'full':
                chk(F, 'secondary.json', f'c image {cid} {s}', [img[row, j]], [0.0]); chk_str(F, 'secondary.json', f'c text {cid} {s}', t, '0'); continue
            d = -S['splits']['recipe'][lab]['ours_minus_this'][f'R2_{s}']['delta']
            chk(F, 'secondary.json', f'c image {cid} {s}', [img[row, j]], [d])
            chk(F, 'secondary.json', f'c text {cid} {s}', [num(t)], [d], 0.005 + 1e-9)
            md = per_salt_md[lab][f'diff R2_{s} [95% CI]']
            chk(F, 'secondary.md', f'c image {cid} {s}', [img[row, j]], [-float(md.split('[')[0])], 0.0005 + 1e-9)
            chk(F, 'tables_rev.md', f'c image {cid} {s} (difference of rounded table cells)', [img[row, j]],
                [num(ABL_TAB[name][f'R2 {s}']) - num(ABL_TAB['Full model'][f'R2 {s}'])], 0.01 + 1e-9)
    blank = [i for i in range(ny) if np.all(np.isnan(img[i]))]
    chk(F, 'layout', 'c blank rows are the six group headers', [len(blank)], [6])


VERDICT = lambda ci: '#cc3311' if ci[1] < 0 else ('#009988' if ci[0] > 0 else '#6e6e6e')


def squash(t): return t.replace('$', '').replace(' ', '').replace('\n', '')


def layout_checks():
    """row labels, panel assignment and verdict colours of the drawn artists."""
    renamed = {OURS: 'Ours', 'staged': 'Staged U-Net \u2192 regressor', 'Step losses off, init kept': 'No step losses',
               'Step losses off, no init': 'No step losses, no init', 'No EDS-pretrained init': 'No EDS init'}
    name = lambda k: renamed.get(k, k)
    # the variant names in fig_models must be the ablation-table names of the same runs
    for lab, cid in (('Step losses off, init kept', 'conconly_init'), ('Step losses off, no init', 'conconly'), ('No EDS-pretrained init', 'noinit'),
                     ('No global bypass', 'noglobal'), ('No global bypass, concept gradient cut', 'noglobal_detach'), ('No crystal branch', 'nocrystal'), ('No SEM branch', 'nosem')):
        run = S['splits']['session'][lab]['runs'][0]
        chk_str('fig_models', 'secondary.json', f'variant {lab}: session run and ablation name', (run.rsplit('_s', 1)[0], name(lab)), (f'sess_{cid}', ABL_NAME[cid]))
    F = 'fig_models'
    for key, v in H[F].items():
        p = key.split('|')
        if p[0] in ('a', 'b') and p[1] in ('mean', 'seeds', 'ens', 'cv379'):
            chk_str(F, 'layout', f'row label of {key}', squash(v['row']), squash(name(p[2])))
        if p[0] in ('a', 'b') and p[1] in ('delta', 'ci'):           # interval axis shares the rows of the R2 axis
            chk(F, 'layout', f'row of {key} equals the row of the same model', [v['y'][0]], [H[F][f'{p[0]}|seeds|{p[2]}']['y'][0]])
        if p[0] == 'c':
            chk_str(F, 'layout', f'row label of {key}', squash(v['row']), squash(name(p[2])))
        if p[0] in ('a', 'b') and p[1] == 'ci':
            chk_str(F, 'layout', f'verdict colour of {key}', v['color'], VERDICT(v['x']))
    for k in (OURS, 'Swin-T', 'EfficientNetV2-S', 'ConvNeXt-T'):
        for q in ('cv', 'day'):
            y = [H[F][f'c|{q}|{k}|{s}']['y'][0] for s in ('CaCl2', 'MgSO4', 'NaHCO3')]
            chk_str(F, 'layout', f'c {q} {k}: blocks from top CaCl2, MgSO4, NaHCO3', bool(y[0] > y[1] > y[2]), True)
    F = 'fig_ablation'
    for key, v in H[F].items():
        p = key.split('|')
        if p[0] == 'a' and p[1] in ('delta', 'ci', 'seeds'):
            chk_str(F, 'layout', f'row label of {key}', squash(v['row']), squash(ABL_NAME[p[2]].replace('z=', 'z = ')))
        if p[0] == 'a' and p[1] == 'ci':
            chk_str(F, 'layout', f'verdict colour of {key}', v['color'], VERDICT(v['x']))
    F = 'fig_predictions'
    for letter, s in (('a', 'CaCl2'), ('b', 'MgSO4'), ('c', 'NaHCO3')):
        sub = {'CaCl2': 'CaCl$_2$', 'MgSO4': 'MgSO$_4$', 'NaHCO3': 'NaHCO$_3$'}[s]
        chk_str(F, 'layout', f'{letter} axis label names {s}', H[F][f'{letter}|points|{s}']['xlabel'], f'Design {sub} (mM)')
    F = 'fig_analysis'
    rows = {'CaMg': 'CaCl2+MgSO4(indicatorG)', 'CaCl2': 'CaCl2', 'MgSO4': 'MgSO4', 'NaHCO3': 'NaHCO3*'}
    nodes = {'D': 'Droplet mask', 'S': 'Crystal seeds', 'A': 'Crystal regions', 'P': 'Region phases', 'R': 'Ring statistics^\\ddagger', 'M': 'Element maps (all 7)',
             'MMgS': 'Mg and S maps only', 'ALL': 'All nodes together'}
    for key, v in H[F].items():
        p = key.split('|')
        if p[0] == 'c' and p[1] in ('share', 'ci'):
            chk_str(F, 'layout', f'row label of {key}', squash(v['row']).replace('_', ''), rows[p[4]])
            chk_str(F, 'layout', f'pathway colour of {key}', v['color' if p[1] == 'ci' else 'mec'], '#0077bb' if p[3] == 'concept' else '#ee7733')
        if p[0] == 'd' and p[2] in ('delta', 'ci'):
            if p[1] == 'full':
                chk_str(F, 'layout', f'row label of {key}', squash(v['row']), squash(nodes[p[4]]))
            else:                                                    # the enlarged axis shares the rows of the full axis
                chk(F, 'layout', f'row of {key} equals the row on the full axis', v['y'], H[F][key.replace('d|zoom|', 'd|full|')]['y'])
            if p[2] == 'ci' and p[3] == 'CaMg':
                chk_str(F, 'layout', f'verdict colour of {key}', v['color'], VERDICT(v['x']))
        if p[0] == 'b' and p[1] == 'mean':
            sub = {'CaCl2': 'CaCl$_2$', 'MgSO4': 'MgSO$_4$', 'NaHCO3': 'NaHCO$_3$'}[p[2]]
            chk_str(F, 'layout', f'axis label of {key}', v['xlabel'], f'Design {sub} (mM)')


# ------------------------------------------------------------------------------------------------ fig_predictions
def check_predictions():
    F = 'fig_predictions'
    G = lambda k: get(F, k)
    runs = runs_of('recipe', 'Ours, 7-run ensemble')
    chk(F, 'secondary.json', 'ensemble has seven member runs', [len(runs)], [7])
    folds = [(np.mean([run_pred(r)[f][1] for r in runs], 0), run_pred(runs[0])[f][2]) for f in range(5)]
    Ps = np.concatenate([p for p, _ in folds]); Ys = np.concatenate([y for _, y in folds])
    sizes = [len(y) for _, y in folds]
    lev = L['splits']['recipe']['objects']
    csv_rows = {(r['key'], r['salt'], float(r['level_mM'])): r for r in csv.DictReader(open(RES / 'rev_eval_extra/levels_by_level.csv')) if r['split'] == 'recipe'}
    for letter, s in (('a', 'CaCl2'), ('b', 'MgSO4'), ('c', 'NaHCO3')):
        j = SK.index(s); off = np.array(G(f'{letter}|points|{s}')['offsets'])
        chk(F, 'pred_test.npz', f'{letter} {s}: 625 predicted points', off[:, 1], Ps[:, j], 1e-6)
        chk(F, 'pred_test.npz', f'{letter} {s}: design level of each point (jitter within 0.045 mM)', off[:, 0], Ys[:, j], 0.045 + 1e-6)
        # metrics recomputed from the drawn points
        parts = np.split(np.arange(625), np.cumsum(sizes)[:-1])
        r2f = np.mean([r2(off[i, 1], Ys[i, j]) for i in parts]); maef = np.mean([mae(off[i, 1], Ys[i, j]) for i in parts])
        e = S['splits']['recipe']['Ours, 7-run ensemble']['mean']; tab = TR['Ours, 7-run ensemble']
        chk(F, 'secondary.json', f'{letter} {s}: R2 from drawn points', [r2f], [e[f'R2_{s}']], 1e-6)
        chk(F, 'secondary.json', f'{letter} {s}: MAE from drawn points', [maef], [e[f'MAE_{s}']], 1e-6)
        t = G(f'{letter}|text|{s}')['text']
        m = re.match(r'R² = ([\d.]+)\nMAE = ([\d.]+) mM', t)
        chk_tab(F, 'tables_rev.md', f'{letter} {s}: printed R2', float(m.group(1)), tab[f'R2 {s}']); chk_tab(F, 'tables_rev.md', f'{letter} {s}: printed MAE', float(m.group(2)), tab[f'MAE {s}'])
        lv = LEVELS[s]
        mean = G(f'{letter}|mean|{s}')
        chk(F, 'levels.json', f'{letter} {s}: level means x', mean['x'], lv)
        chk(F, 'levels.json', f'{letter} {s}: level means', mean['y'], [lev['ours_ens']['levels'][s][f'{l:g}']['mean_pred'] for l in lv], 1e-6)
        for l in lv:
            bar = G(f'{letter}|sd|{s}|{l:g}')
            sel = np.isclose(Ys[:, j], l); mu, sd = Ps[sel, j].mean(), Ps[sel, j].std()
            chk(F, 'pred_test.npz', f'{letter} {s} {l:g}: mean +- SD bar', bar['y'], [mu - sd, mu + sd], 1e-6)
            chk(F, 'levels.json', f'{letter} {s} {l:g}: SD', [(bar['y'][1] - bar['y'][0]) / 2], [lev['ours_ens']['levels'][s][f'{l:g}']['sd_pred']], 1e-6)
        for q, field in (('bias', 'bias'), ('mae', 'MAE')):
            for which, key in (('ens', 'ours_ens'), ('single', 'ours')):
                d = G(f'd|{q}|{which}|{s}')
                chk(F, 'levels.json', f'd {q} {which} {s} x', d['x'], lv)
                chk(F, 'levels.json', f'd {q} {which} {s}', d['y'], [lev[key]['levels'][s][f'{l:g}'][field] for l in lv], 1e-6)
                chk(F, 'levels_by_level.csv', f'd {q} {which} {s}', d['y'], [float(csv_rows[(key, s, l)][field]) for l in lv], 1e-6)


# ------------------------------------------------------------------------------------------------ fig_analysis
def _phase_hex():
    """phase colours of the image figures, parsed from img_common.py (not imported)."""
    src = (ROOT / 'scripts/rev_figs/img_common.py').read_text()
    rgb = ast.literal_eval(re.search(r'^PH_COL = np\.array\((\[\[.*?\]\])\)', src, re.M).group(1))
    return ['#' + ''.join(f'{int(round(255 * v)):02x}' for v in c) for c in rgb]


PHASE_HEX = _phase_hex()


def check_analysis():
    F = 'fig_analysis'
    G = lambda k: get(F, k)
    runs = [f'main_recipe_s{i}' for i in range(5)]
    meta = {}
    meta_path = next(p for p in (Path(os.environ.get('COFFEE_DATASET_ROOT') or Path(os.environ.get('COFFEE_ROOT') or Path(__file__).resolve().parents[4]).parent / 'CoffeeRing_Crystallization_Dataset') / 'metadata/samples.csv',) if p.is_file())
    for r in csv.DictReader(open(meta_path)):
        meta[f"T{int(r['table'])}_S{int(r['sample'])}_{int(r['replicate'])}_rep"] = [float(r[f'{s}_mM']) for s in SK]
    per = []
    for run in runs:
        Z = defaultdict(list)
        for f in range(5):
            with np.load(RES / 'rev_extra' / run / f'fold{f}' / 'identity.npz') as z:
                for k in ('sample_ids', 'phase_frac', 'prof_pred', 'prof_ref'): Z[k].append(z[k])
        per.append({k: np.concatenate(v) for k, v in Z.items()})
    ids = [str(i) for i in per[0]['sample_ids']]
    chk(F, 'identity.npz', 'a/b: 625 test droplets, identical across seeds', [len(set(ids)), int(all([str(i) for i in p['sample_ids']] == ids for p in per))], [625, 1])
    Y = np.array([meta[i] for i in ids])
    st = N['data']['identity']['mean_over_seeds']
    macro = {'C': 'RadC', 'Ca': 'RadCa', 'Cl': 'RadCl', 'Mg': 'RadMg', 'Na': 'RadNa', 'O': 'RadO', 'S': 'RadS'}
    for ei, el in enumerate(ELEMENTS):
        for key, nm in (('prof_pred', 'pred'), ('prof_ref', 'ref')):
            q = []
            for p in per:
                x = p[key][:, ei].astype(float); x = x / np.maximum(x.mean(1, keepdims=True), 1e-6)
                q.append([np.percentile(x, a, 0) for a in (25, 50, 75)])
            q = np.mean(q, 0)
            for a, name in enumerate(('q25', 'q50', 'q75')):
                d = G(f'a|{nm}|{name}|{el}')
                chk(F, 'identity.npz', f'a {nm} {name} {el}', d['y'], q[a], 1e-6)
                chk(F, 'layout', f'a {nm} {name} {el} radius', d['x'], (np.arange(10) + 0.5) / 10)
        rs = []
        for p in per:
            a = p['prof_pred'][:, ei].astype(float); b = p['prof_ref'][:, ei].astype(float)
            a = a / np.maximum(a.mean(1, keepdims=True), 1e-6); b = b / np.maximum(b.mean(1, keepdims=True), 1e-6)
            rs.append(np.median([np.corrcoef(u, v)[0, 1] for u, v in zip(a, b) if u.std() > 0 and v.std() > 0]))
        t = G(f'a|title|{el}')['text']; shown = float(t.split('=')[1])
        chk(F, 'identity.npz', f'a title r {el}', [shown], [np.mean(rs)], 0.005 + 1e-9)
        chk(F, 'numbers_rev.json', f'a title r {el}', [shown], [st['radial_median_r'][el]], 0.005 + 1e-9)
        chk(F, 'numbers_rev.json', f'a title r {el} (macro {macro[el]})', [shown], [float(N['macros'][macro[el]]['tex'])], 1e-9)
    fr = np.stack([100 * p['phase_frac'].astype(float) for p in per])
    PH = ['gypsum', 'halite', 'other']
    for s in SK:
        j = SK.index(s); lv = LEVELS[s]
        for k, ph in enumerate(PH):
            m = G(f'b|mean|{s}|{ph}')
            ref = [st['by_level'][s][f'{l:g}']['phase_area_percent'][ph] for l in lv]
            chk(F, 'numbers_rev.json', f'b mean {s} {ph}', m['y'], ref, 1e-6); chk(F, 'layout', f'b mean x {s} {ph}', m['x'], lv)
            chk(F, 'identity.npz', f'b mean {s} {ph}', m['y'], [fr[:, np.isclose(Y[:, j], l), k].mean() for l in lv], 1e-6)
            for i, l in enumerate(lv):
                sel = np.isclose(Y[:, j], l); se = np.mean([f[sel, k].std(ddof=1) / math.sqrt(sel.sum()) for f in fr])
                bar = G(f'b|se|{s}|{ph}|{l:g}')
                chk(F, 'identity.npz', f'b s.e. bar {s} {ph} {l:g}', bar['y'], [m['y'][i] - se, m['y'][i] + se], 1e-6)
            t = G(f'b|label|{s}|{ph}')['text']; rho = num(t.split('=')[1])
            chk_str(F, 'layout', f'b label phase {s} {ph}', t.split()[0], ph)
            chk_str(F, 'img_common.py', f'b line colour {s} {ph} = image figures', m['color'], PHASE_HEX[k])
            chk_str(F, 'img_common.py', f'b error-bar colours {s} {ph} = image figures', sorted({H[F][f'b|se|{s}|{ph}|{l:g}']['color'] for l in lv}), [PHASE_HEX[k]])
            chk_str(F, 'layout', f'b label colour {s} {ph}', H[F][f'b|label|{s}|{ph}']['color'], PHASE_HEX[k] if ph != 'other' else '#8a6d00')
            chk(F, 'numbers_rev.json', f'b rho {s} {ph}', [rho], [st['phase_salt_spearman'][ph][s]], 0.005 + 1e-9)
            chk(F, 'identity.npz', f'b rho {s} {ph}', [rho], [np.mean([spearmanr(Y[:, j], f[:, k])[0] for f in fr])], 0.005 + 1e-9)
    # (c) shares
    lead = {r['模型']: r for r in IMD['主要泄漏指标 G 与两条通路的份额（R10，CaCl2 与 MgSO4）']}
    md_row = {'recipe': lead['主模型（按配方划分）'], 'session': lead['主模型（按天留出划分）']}
    swap_md = {'recipe': IMD['换人实验：主模型（按配方划分）'], 'session': IMD['换人实验：主模型（按天留出划分）']}
    for split, key in (('recipe', 'main_recipe'), ('session', 'main_session')):
        lk = I['swap'][key]['leakage']
        chk_str(F, 'interventions.json', f'c donors of {split}', (lk['set'], lk['n_seeds']), ('R10', 5))
        for path, share, cond in (('concept', 'concept_share', 'X_C'), ('bypass', 'bypass_share', 'X_B')):
            for s in ('CaMg', 'CaCl2', 'MgSO4', 'NaHCO3'):
                v = G(f'c|share|{split}|{path}|{s}')['x']; c = G(f'c|ci|{split}|{path}|{s}')['x']
                chk(F, 'interventions.json', f'c share+ci {split} {path} {s}', v + c, [lk[share][s]['value']] + lk[share][s]['ci95'])
                if s != 'CaMg':
                    rows = [r for r in I['swap'][key]['rows'] if r['condition'] == cond and r['set'] == 'R10' and r['donor_table'] == 'all']
                    assert len(rows) == 1
                    rho = rows[0]['salts'][s]['rho']
                    chk(F, 'interventions.json', f'c share = rho of {cond} {split} {s}', v + c, [rho['value']] + rho['ci95'])
                    md = [r for r in swap_md[split] if r['条件'] == cond and r['供体集'] == 'R10'][0]
                    chk_ci_tab(F, 'interventions.md', f'c rho {split} {cond} {s}', v[0], c, md[f'ρ {s}'])
                if s == 'CaMg':
                    chk_ci_tab(F, 'interventions.md', f'c share {split} {path} CaMg', v[0], c, md_row[split]['旁路份额' if path == 'bypass' else '概念通路份额'])
                elif path == 'bypass':
                    chk_ci_tab(F, 'interventions.md', f'c bypass share {split} {s}', v[0], c, md_row[split][f'旁路份额 {s}'])
    t = G('c|G')['text']
    nums = [float(x) for x in re.findall(r'(\d\.\d{3})', t)]
    ref = []
    for key in ('main_recipe', 'main_session'):
        g = I['swap'][key]['leakage']['G_CaMg']; ref += [g['value']] + g['ci95']
    chk(F, 'interventions.json', 'c G text (recipe, then days held out)', nums, ref, 0.0005 + 1e-9)
    chk_ci_tab(F, 'interventions.md', 'c G recipe', nums[0], nums[1:3], md_row['recipe']['G'])
    chk_ci_tab(F, 'interventions.md', 'c G days held out', nums[3], nums[4:6], md_row['session']['G'])
    for split in ('recipe', 'session'):
        lk = I['swap'][f'main_{split}']['leakage']
        chk(F, 'interventions.json', f'c definition printed in the figure: G = concept share - bypass share ({split})', [lk['G_CaMg']['value']],
            [lk['concept_share']['CaMg']['value'] - lk['bypass_share']['CaMg']['value']], 1e-9)
    # (d) reference - control
    con = {(c['a'], c['b']): c for c in I['node']['main_recipe']['contrast_reference_minus_control']}
    md = {r['对比'].replace(' ', ''): r for r in IMD['节点级干预：主模型（按配方划分）（5 个种子，625 滴）::参考减同形式对照（单节点的主要对比）']}
    nodes = {'D': ('D_ref', 'D_ctl'), 'S': ('S_ref', 'S_ctl'), 'A': ('A_ref', 'A_ctl'), 'P': ('P_ref', 'P_ctl'), 'R': ('R_ref', 'orig'),
             'M': ('M_ref', 'M_ctl'), 'MMgS': ('M_refMgS', 'M_ctlMgS'), 'ALL': ('REF_ALL', 'CTL_ALL')}
    n_drawn = 0
    for key, pair in nodes.items():
        row = md[f'{pair[0]}−{pair[1]}']
        for q, col in (('CaMg', 'ΔR2 CaMg [95% CI]'), ('NaHCO3', 'ΔR2 NaHCO3 [95% CI]')):
            ref = con[pair]['difference'][f'R2_{q}']
            for panel in ('full', 'zoom'):
                if f'd|{panel}|delta|{q}|{key}' in H[F]:
                    d = G(f'd|{panel}|delta|{q}|{key}')['x']; c = G(f'd|{panel}|ci|{q}|{key}')['x']; n_drawn += 1
                    chk(F, 'interventions.json', f'd {panel} {q} {key}', d + c, [ref['delta']] + ref['ci95'])
                    chk_ci_tab(F, 'interventions.md', f'd {panel} {q} {key}', d[0], c, row[col])
                else:
                    chk_str(F, 'interventions.json', f'd {panel} off-scale {q} {key}', (G(f'd|{panel}|off|{q}|{key}')['text'], max([ref['delta']] + ref['ci95']) < -0.0105), ('off scale', True))
    chk(F, 'layout', 'd: 8 nodes x 2 salt groups on the full axis, 5 x 2 on the enlarged axis', [n_drawn], [26])


# ------------------------------------------------------------------------------------------------ fig_radar
def check_radar():
    F = 'fig_radar'
    G = lambda k: get(F, k)
    span = np.array([1.75, 1.5, 1.75])
    baselines = [k for k, e in S['splits']['session'].items() if e['kind'] == 'baseline']
    chk(F, 'secondary.json', 'eleven SEM-only baselines', [len(baselines)], [11])
    reconstructed = {}
    for letter, split in (('a', 'recipe'), ('b', 'session')):
        keys = [OURS] + baselines + (['staged'] if split == 'recipe' else [])
        chk(F, 'layout', f'{letter}: models drawn', [len([k for k in H[F] if k.startswith(f'{letter}|line|')])], [len(keys)])
        M = []
        for k in keys:
            if k == 'staged':
                row = N['data']['reference']['rows']['staged']; m = row['mean']; hard = row['hardness']['accuracy']; ens = R['groups'][STAGED_KEY]
                runs = ens['runs']
                kw = dict(results='cv5_tta', fname='pred_test_tta.npz')
                ensv = N['macros']['RseqEnsThree']['value']
            else:
                e = S['splits'][split][k]; m = e['mean']; hard = N['data'][split]['groups'][k]['hardness']['accuracy']; ensv = e['seed_ensemble']['R2_mean3']; runs = e['runs']; kw = {}
            nm = float(np.mean([m[f'MAE_{s}'] / sp for s, sp in zip(SK, span)]))
            vals = [m['R2_NaHCO3'], m['R2_CaCl2'], m['R2_MgSO4'], hard, 1 - nm, ensv]
            M.append(vals)
            # the same six numbers recomputed from the prediction files
            mode = 'fold' if split == 'recipe' else 'pooled'
            sc = [score(r, mode, **kw) for r in runs]
            r2s = np.mean([a for a, _ in sc], 0); maes = np.mean([b for _, b in sc], 0)
            folds = [(np.mean([run_pred(r, **kw)[f][1] for r in runs], 0), run_pred(runs[0], **kw)[f][2]) for f in range(5)]
            if mode == 'fold': ens_re = np.mean([r2(p, y) for p, y in folds], 0).mean()
            else: ens_re = r2(np.concatenate([p for p, _ in folds]), np.concatenate([y for _, y in folds])).mean()
            acc = []
            for r in runs:
                d = []
                for f in range(5):
                    with np.load(RES / kw.get('results', 'cv5') / r / f'fold{f}' / kw.get('fname', 'pred_test.npz')) as z:
                        p = z['pred_point'] if 'pred_point' in z.files else z['pred']; t = z['target']
                    cls = lambda e_: np.digitize(100.09 * (e_[:, 1].astype(float) + e_[:, 3].astype(float)), [60, 120, 180])
                    d.append(cls(p) == cls(t))
                acc.append(np.mean([x.mean() for x in d]) if mode == 'fold' else np.concatenate(d).mean())
            chk(F, 'pred_test.npz', f'{letter} six metrics {k}', vals, [r2s[0], r2s[1], r2s[2], np.mean(acc), 1 - np.mean(maes / span), ens_re], 1e-6)
            tab = TR if split == 'recipe' else TS
            tname = 'Ours, single model' if k == OURS else ('Staged U-Net → regressor' if k == 'staged' else k)
            for i, s in enumerate(SK):
                chk_tab(F, 'tables_rev.md', f'{letter} R2 {s} {k}', vals[i], tab[tname][f'R2 {s}'])
            chk_tab(F, 'tables_rev.md', f'{letter} hardness acc. {k}', 100 * vals[3], tab[tname]['hardness acc.'])
            chk(F, 'tables_rev.md', f'{letter} 1 - norm. MAE {k} (from rounded table MAE)', [vals[4]], [1 - np.mean([num(tab[tname][f'MAE {s}']) / sp for s, sp in zip(SK, span)])], 0.0034)
        M = np.array(M)
        use = [i for i, k in enumerate(keys) if not (split == 'session' and k == 'EfficientNet-B4')]
        lo = M[use].min(0); hi = M[use].max(0); pad = np.maximum(0.05 * (hi - lo), 0.005); lo, hi = lo - pad, np.minimum(hi + pad, 1.0)
        for i in range(6):
            chk_str(F, 'secondary.json', f'{letter} axis range {i}', G(f'{letter}|range|{i}')['text'], f'{mn(f"{lo[i]:.2f}")} to {mn(f"{hi[i]:.2f}")}')
        for k, vals in zip(keys, M):
            d = G(f'{letter}|line|{k}')
            exp = np.maximum((vals - lo) / (hi - lo), 0)
            chk(F, 'secondary.json', f'{letter} radius {k}', d['y'], np.r_[exp, exp[0]], 1e-9)
            chk(F, 'layout', f'{letter} angles {k}', d['x'], np.r_[np.arange(6) * np.pi / 3, 0], 1e-9)
            inv = np.array(d['y'][:6]) * (hi - lo) + lo
            on = (np.array(d['y'][:6]) > 0)
            reconstructed[(letter, k)] = (inv, on)
        if split == 'session':
            i = keys.index('EfficientNet-B4')
            chk(F, 'secondary.json', 'b EfficientNet-B4: axes clipped at the centre (CaCl2, MgSO4, 1-nMAE, seed-ens)',
                [int(v <= a) for v, a in zip(M[i], lo)], [0, 1, 1, 0, 1, 1])
    # (c)
    cols = [('drop_iou', 'drop IoU'), ('r_s4', 'map r'), ('seed_P', 'seed P'), ('area_r', 'area r'), ('phase_bacc', 'phase bacc'), ('R2', 'R2 3 salts')]
    rows = ['full', 'noinit', 'conconly_init', 'conconly', 'nomap', 'nocrystal', 'fixeddisk', 'cellpose']
    chk(F, 'layout', 'c: settings drawn', [len([k for k in H[F] if k.startswith('c|line|')])], [len(rows)])
    M = []
    for cid in rows:
        runs = S['splits']['recipe'][abl_label(cid)]['runs']; v = []
        for m, _ in cols:
            if m == 'R2': v.append(S['splits']['recipe'][abl_label(cid)]['mean']['R2_mean3'])
            else:
                x = [run_metric(r, m) for r in runs]; v.append(np.nan if any(a is None for a in x) else float(np.mean(x)))
        M.append(v)
    M = np.array(M)
    lo = np.nanmin(M, 0); hi = np.nanmax(M, 0); pad = np.maximum(0.05 * (hi - lo), 0.005); lo, hi = lo - pad, np.minimum(hi + pad, 1.0)
    for i in range(6):
        chk_str(F, 'metrics.json', f'c axis range {i}', G(f'c|range|{i}')['text'], f'{mn(f"{lo[i]:.2f}")} to {mn(f"{hi[i]:.2f}")}')
    for cid, vals in zip(rows, M):
        d = G(f'c|line|{cid}'); y = np.array(d['y'][:6], float); exp = (vals - lo) / (hi - lo)
        ok = ~np.isnan(exp)
        chk(F, 'metrics.json', f'c radius {cid}', y[ok], exp[ok], 1e-6)
        chk(F, 'layout', f'c missing axes {cid}', (~np.isnan(y)).astype(int), ok.astype(int))
        for i, (m, col) in enumerate(cols):
            if ok[i]: chk_tab(F, 'tables_rev.md', f'c {m} {cid} (read back from the radius)', float(y[i] * (hi[i] - lo[i]) + lo[i]), ABL_TAB[ABL_NAME[cid]][col])
            else: chk_str(F, 'tables_rev.md', f'c {m} {cid} missing', ABL_TAB[ABL_NAME[cid]][col], '--')


# ------------------------------------------------------------------------------------------------ run
# the interventions.md repeats sub-headings per model: key them by "section::sub-heading"
_sec, _sub, _hdr = None, None, None
for ln in (RES / 'rev_eval_extra/interventions.md').read_text().splitlines():
    if ln.startswith('## '): _sec, _sub, _hdr = ln[3:].strip(), None, None; continue
    if ln.startswith('### '): _sub, _hdr = ln[4:].strip(), None; continue
    if ln.startswith('|') and _sub:
        cells = [c.strip().replace('\\|', '|') for c in re.split(r'(?<!\\)\|', ln.strip().strip('|'))]
        if _hdr is None: _hdr = cells; continue
        if set(''.join(cells)) <= set('-: '): continue
        IMD.setdefault(f'{_sec}::{_sub}', []).append(dict(zip(_hdr, cells)))
    elif not ln.startswith('|'): _hdr = None

for fn in (check_models, check_ablation, check_predictions, check_analysis, check_radar, layout_checks):
    fn()

FIGS = ('fig_models', 'fig_ablation', 'fig_predictions', 'fig_analysis', 'fig_radar')
chk('all', 'layout', 'the five figures are present', [sum(f in H for f in FIGS)], [5])
# number of drawn items expected from the experiment design (guards against a check that silently skips)
count = lambda f, pre: len([k for k in H[f] if k.startswith(pre)])
for f, pre, n in (('fig_models', 'a|mean|', 13), ('fig_models', 'a|delta|', 12), ('fig_models', 'a|ens|', 5), ('fig_models', 'b|seeds|', 19), ('fig_models', 'b|mean|', 18),
                  ('fig_models', 'b|delta|', 17), ('fig_models', 'b|cv379|', 19), ('fig_models', 'c|', 24), ('fig_ablation', 'a|delta|', 21), ('fig_ablation', 'a|seeds|', 21),
                  ('fig_ablation', 'c|value|', 66), ('fig_predictions', 'd|', 12), ('fig_predictions', 'a|sd|', 5), ('fig_analysis', 'a|', 49), ('fig_analysis', 'b|mean|', 9),
                  ('fig_analysis', 'b|se|', 45), ('fig_analysis', 'c|share|', 16), ('fig_radar', 'a|line|', 13), ('fig_radar', 'b|line|', 12), ('fig_radar', 'c|line|', 8)):
    chk(f, 'layout', f'number of drawn items {pre}', [count(f, pre)], [n])
chk('fig_ablation', 'layout', 'b: marker rows or n/a for 22 settings x 5 metrics', [len([k for k in H['fig_ablation'] if k.startswith('b|') and not k.startswith('b|refline')])], [110])
unused = sorted((f, k) for f in H for k in H[f] if (f, k) not in USED)
fails = [r for r in LOG if not r[6]]
sha = lambda p: hashlib.sha256(Path(p).read_bytes()).hexdigest()
lines = ['Check of the plotted values of fig_models, fig_ablation, fig_predictions, fig_analysis, fig_radar', '']
lines.append(f'tagged artists read back from the figures: {sum(len(v) for v in H.values())}; never compared: {len(unused)}')
lines.append(f'comparisons: {len(LOG)}; failed: {len(fails)}')
lines.append('')
lines.append(f'{"figure":16s} {"source":22s} {"comparisons":>11s} {"numbers":>8s} {"failed":>6s} {"max |diff|":>11s}')
agg = defaultdict(lambda: [0, 0, 0, 0.0])
for f, src, key, d, r, tol, ok, diff in LOG:
    a = agg[(f, src)]; a[0] += 1; a[1] += int(np.size(d)) if not isinstance(d, (str, bool, tuple)) else 1; a[2] += int(not ok)
    if math.isfinite(diff): a[3] = max(a[3], diff)
for (f, src), (n, k, bad, mx) in sorted(agg.items()):
    lines.append(f'{f:16s} {src:22s} {n:11d} {k:8d} {bad:6d} {mx:11.2e}')
lines.append('')
for r in fails[:200]:
    lines.append(f'FAIL {r[0]} | {r[1]} | {r[2]} | drawn {str(r[3])[:120]} | reference {str(r[4])[:120]} | tol {r[5]}')
for f, k in unused[:100]:
    lines.append(f'NOT COMPARED {f} | {k}')
lines.append('')
lines.append('sha256')
for p in ('rev_eval/secondary.json', 'rev_eval/primary.json', 'rev_eval_extra/tables_rev.md', 'rev_eval_extra/numbers_rev.json', 'rev_eval_extra/interventions.json',
          'rev_eval_extra/interventions.md', 'rev_eval_extra/levels.json', 'rev_eval_extra/reference.json'):
    lines.append(f'  {sha(RES / p)}  results/{p}')
for p in sorted(FIG.glob('fig_*')) + [FIG / 'figures_results_plotted.json']:
    if p.stem.split('.')[0] in H or p.name == 'figures_results_plotted.json': lines.append(f'  {sha(p)}  {p.name}')
for p in ('scripts/rev_figs/make_figures_rev_results_legib.py', 'scripts/rev_figs/check_figures_rev_results_legib.py'):
    lines.append(f'  {sha(ROOT / p)}  {p}')
txt = '\n'.join(lines) + '\n'
(FIG / 'figures_results_check.txt').write_text(txt)
(FIG / 'figures_results_check.json').write_text(json.dumps([dict(figure=f, source=s, item=k, drawn=d, reference=r, tolerance=t, ok=o) for f, s, k, d, r, t, o, _ in LOG], ensure_ascii=False, default=float))
print(txt)
sys.exit(1 if fails or unused else 0)
